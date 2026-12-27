// moving_parts.rhai - works any model ModelGen wrote as moving parts (modelgen/moving.py).
//
// It goes on the entity that has the model. Everything it knows is in the manifest: what moves,
// how, how far, and what a player is told. Near a part with a prompt, `interact` takes it to its
// next state. From another script:
//
//     fire_event_data("part_set", #{ part: "Rudder", to: "to_port" });       // a state, or a number
//     fire_event_data("part_set", #{ part: "GunUpper1_S", to: "run_in", seconds: 0.2 });   // it has fired
//
// `of: "<entity>"` says which ship, when there are several. It answers with `part_moves`,
// `part_there` and `part_refused` (#{ of, part, state, because }), for sounds and for rules.

let ship = #{
    parts: #{},           // name -> what the manifest says, and how it stands now
    order: [],
    by_id: #{},
    lines: [],
    busy: [],             // the names of those on their way
    ready: false,
    tries: 0,
    me_name: "",
};

fn on_init() { ship.open(); }
fn on_update() { ship.go_on(); }
fn on_event(name, data) { ship.hear(name, data); }

fn open() {
    this.me_name = entity_name(self_entity());
    let book = load_data("models/ASSET.parts.toml");
    if book == () { this.tries = 1000; return; }
    // The model may still be loading. Its nodes are entities only once it has.
    let last = book.parts.keys()[0];
    if get_entity(this.me_name + "__" + book.parts[last].node) < 0 {
        this.tries += 1;
        if this.tries == 600 { log_warn(this.me_name + ": its model has no " + book.parts[last].node); }
        return;
    }
    for name in book.parts.keys() {
        let part = book.parts[name];
        let id = get_entity(this.me_name + "__" + part.node);
        if id < 0 { log_warn(this.me_name + ": no " + part.node); continue; }
        part.id = id;
        part.home = get_position(id);
        part.stood = get_rotation_quat(id);
        part.pos = part.home;
        part.turned = part.stood;
        part.state = if "states" in part { part.states[0] } else { "" };
        part.value = if "values" in part { part.values[0] } else { 0.0 };
        part.leads = [];
        this.parts[name] = part;
        this.order.push(name);
        this.by_id["" + id] = name;
        if "prompt" in part {
            set_field(id, "interactable", "prompt_text", part.prompt);
            set_field(id, "interactable", "range", part.reach);
            set_field(id, "interactable", "enabled", true);
        }
        if "box" in part {                              // it stands in the way, wherever it is
            set_field(id, "rigidbody", "body_type", "static");
            set_field(id, "collider", "shape", "box");
            set_field(id, "collider", "size", part["box"]);
            set_field(id, "collider", "offset", part.box_at);
        }
    }
    for name in this.order {
        if "follows" in this.parts[name] { this.parts[this.parts[name].follows].leads.push(name); }
    }
    for name in this.order { this.place(name, this.parts[name].value); }
    if "lines" in book {
        for name in book.lines.keys() {
            let line = book.lines[name];
            let id = get_entity(this.me_name + "__" + line.node);
            if id < 0 { continue; }
            line.id = id;
            this.lines.push(line);
        }
    }
    this.haul();
    // Flint reads a draw distance from an entity or the one it hangs on, and no further up. Parts hang on parts.
    let me = self_entity();
    if has_component(me, "lod") {
        let as_far_as = get_field(me, "lod", "draw_distance");
        for name in this.order { set_field(this.parts[name].id, "lod", "draw_distance", as_far_as); }
        for line in this.lines { set_field(line.id, "lod", "draw_distance", as_far_as); }
    }
    this.ready = true;
}

fn go_on() {
    if !this.ready {
        if this.tries < 600 { this.open(); }
        return;
    }
    if is_action_just_pressed("interact") {
        let near = find_nearest_interactable();
        if near != () {
            let key = "" + near.entity;
            if key in this.by_id { this.next_state(this.by_id[key]); }
        }
    }
    if this.busy.is_empty() { return; }
    let still = [];
    let dt = delta_time();
    let now = this.busy;
    this.busy = [];
    for name in now {
        if this.step(name, dt) { still.push(name); }
    }
    for name in this.busy { if !(name in still) { still.push(name); } }      // some spring back
    this.busy = still;
    this.haul();
}

fn hear(name, data) {
    if name != "part_set" || !this.ready { return; }
    if "of" in data && data.of != this.me_name { return; }
    if !(data.part in this.parts) { return; }
    let seconds = if "seconds" in data { data.seconds } else { -1.0 };
    this.send(data.part, data.to, seconds);
}

fn next_state(name) {
    let part = this.parts[name];
    if !("states" in part) { return; }
    let k = which(part.states, part.state);
    this.send(name, part.states[(k + 1) % part.states.len()], -1.0);
}

fn send(name, to, seconds) {
    let part = this.parts[name];
    let state = "";
    let value = to;
    if type_of(to) == "string" {
        let k = if "states" in part { which(part.states, to) } else { -1 };
        if k < 0 { log_warn(this.me_name + ": " + name + " has no state " + to); return; }
        state = to;
        value = part.values[k];
    }
    value = value.to_float();
    // A lid cannot shut on a gun that is run out, nor a gun run out through a shut lid.
    if "waits_for" in part && value != 0.0 && this.parts[part.waits_for].value < part.waits_until - 0.001 {
        fire_event_data("part_refused", #{ of: this.me_name, part: name, state: state, because: part.waits_for });
        return;
    }
    for other in this.order {
        let o = this.parts[other];
        if "waits_for" in o && o.waits_for == name && value < o.waits_until - 0.001 && (o.value != 0.0 || o.goal_is_off == true) {
            fire_event_data("part_refused", #{ of: this.me_name, part: name, state: state, because: other });
            return;
        }
    }
    let time = if seconds >= 0.0 { seconds } else { part.seconds };
    this.parts[name].state = state;
    this.parts[name].from = part.value;
    this.parts[name].goal = value;
    this.parts[name].goal_is_off = value != 0.0;
    this.parts[name].clock = 0.0;
    this.parts[name].time = time.to_float();
    fire_event_data("part_moves", #{ of: this.me_name, part: name, state: state });
    if !(name in this.busy) { this.busy.push(name); }
    this.stir(name, true);
}

// A body that never stirs is one that can be walked on: Flint's walker sticks to a kinematic floor (chrischaps/Flint#2447).
// So a hatch or a door is kinematic only while it is on its way.
fn stir(name, moving) {
    let part = this.parts[name];
    if "box" in part { set_field(part.id, "rigidbody", "body_type", if moving { "kinematic" } else { "static" }); }
    for other in part.leads { this.stir(other, moving); }
}

// One part a little further on its way. False when it has got there.
fn step(name, dt) {
    let part = this.parts[name];
    if "turns" in part && part.goal != 0.0 {                         // round and round until it is stopped
        this.place(name, (part.value + dt * 360.0 / max(part.time, 0.01)) % 360.0);
        return true;
    }
    if "turns" in part { this.place(name, part.value); this.stir(name, false); return false; }
    let clock = part.clock + dt;
    this.parts[name].clock = clock;
    let t = if part.time <= 0.0 { 1.0 } else { min(clock / part.time, 1.0) };
    this.place(name, part.from + (part.goal - part.from) * t * t * (3.0 - 2.0 * t));
    if t < 1.0 { return true; }
    this.stir(name, false);
    fire_event_data("part_there", #{ of: this.me_name, part: name, state: part.state });
    if "returns" in part && part.goal != 0.0 { this.send(name, part.states[0], -1.0); }
    return false;
}

fn place(name, value) {
    let part = this.parts[name];
    this.parts[name].value = value;
    if part.moves == "hinge" {
        let q = and_then(part.stood, about(point(part.axis), value));
        this.parts[name].turned = q;
        set_rotation_quat(part.id, q.x, q.y, q.z, q.w);
    } else if part.moves == "slide" {
        let d = turned_by(part.stood, point(part.axis));
        let p = #{ x: part.home.x + d.x * value, y: part.home.y + d.y * value, z: part.home.z + d.z * value };
        this.parts[name].pos = p;
        set_position(part.id, p.x, p.y, p.z);
    } else if part.moves == "swap" {
        for k in 0..part.states.len() {
            let on = part.values[k] == value || (k == 0 && value == 0.0);
            let child = this.parts[name + part.states[k]].id;
            set_visible(child, on);
            if on { this.parts[name].state = part.states[k]; }
        }
    }
    if part.kind == "lantern" {
        let lamp = get_entity(this.me_name + "_light_" + name);
        if lamp >= 0 { set_visible(lamp, value > 0.5); }
    }
    for other in part.leads {
        let o = this.parts[other];
        if o.moves == "swap" && value != value.floor() { continue; }        // a sail is set or it is not
        this.place(other, value * o.ratio);
    }
}

// Every rope from where it is made fast to what it holds.
fn haul() {
    for line in this.lines {
        if "shown_with" in line {
            let on = this.parts[line.shown_with].state == line.shown_when;
            set_visible(line.id, on);
            if !on { continue; }
        }
        let a = this.stands(line["from"], point(line.from_at));
        let b = this.stands(line["to"], point(line.to_at));
        let way = #{ x: b.x - a.x, y: b.y - a.y, z: b.z - a.z };
        let q = facing(way);
        set_position(line.id, a.x, a.y, a.z);
        set_rotation_quat(line.id, q.x, q.y, q.z, q.w);
        set_scale(line.id, 1.0, 1.0, sqrt(way.x * way.x + way.y * way.y + way.z * way.z) / line.length);
    }
}

// A point on a part, in the space of the outermost one, which the ropes hang from.
fn stands(name, p) {
    let at = name;
    loop {
        let part = this.parts[at];
        if !("parent" in part) { return p; }
        let q = turned_by(part.turned, p);
        p = #{ x: q.x + part.pos.x, y: q.y + part.pos.y, z: q.z + part.pos.z };
        at = part.parent;
    }
}

// (index_of takes a string for the name of a function.)
fn which(list, wanted) {
    for k in 0..list.len() { if list[k] == wanted { return k; } }
    -1
}

fn point(v) { #{ x: v[0].to_float(), y: v[1].to_float(), z: v[2].to_float() } }

// Rotations, written out so that this runs on builds of the engine older than its own quat_*.

fn about(axis, degrees) {
    let h = deg_to_rad(degrees) / 2.0;
    let s = sin(h);
    #{ x: axis.x * s, y: axis.y * s, z: axis.z * s, w: cos(h) }
}

// b, in the space a makes.
fn and_then(a, b) {
    #{
        x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    }
}

fn turned_by(q, v) {
    let r = and_then(and_then(q, #{ x: v.x, y: v.y, z: v.z, w: 0.0 }), #{ x: -q.x, y: -q.y, z: -q.z, w: q.w });
    #{ x: r.x, y: r.y, z: r.z }
}

// The shortest turn that takes ahead (-Z) to a direction. A rope has no up.
fn facing(way) {
    let n = sqrt(way.x * way.x + way.y * way.y + way.z * way.z);
    if n < 0.000001 { return #{ x: 0.0, y: 0.0, z: 0.0, w: 1.0 }; }
    let d = #{ x: way.x / n, y: way.y / n, z: way.z / n };
    let w = 1.0 - d.z;
    if w < 0.000001 { return #{ x: 0.0, y: 1.0, z: 0.0, w: 0.0 }; }         // right astern
    let q = #{ x: d.y, y: -d.x, z: 0.0, w: w };
    let l = sqrt(q.x * q.x + q.y * q.y + w * w);
    #{ x: q.x / l, y: q.y / l, z: 0.0, w: w / l }
}
