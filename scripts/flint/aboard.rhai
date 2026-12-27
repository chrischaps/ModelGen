// aboard.rhai - somebody to walk about on a model of moving parts, and look at it.
//
// tools/flint_lab.py <name> --walk puts this in a scene with a player. The ladders and the places come
// from the same manifest as everything else. Not for a game: a game has a player of its own.

let me = #{
    id: -1,
    ways: [],
    places: [],           // [name, point], in the order somebody would be shown round
    at: 0,
    climb: (),            // from, to, onto, and how far along
    outside: false,
    turned: 0.9,          // round the ship, when looked at from outside
    middle: (),
    far: 60.0,
    said: "",
    said_for: 0.0,
};

fn on_init() { me.board(); }
fn on_update() { me.live(); }
fn on_event(name, data) { me.hear(name, data); }
fn on_draw_ui() { me.show(); }

fn board() {
    this.id = get_entity("player");
    let book = load_data("models/ASSET.parts.toml");
    if "ways" in book {
        for name in book.ways.keys() { this.ways.push(#{ name: name, foot: point(if "step" in book.ways[name] { book.ways[name].step } else { book.ways[name].foot }),
            head: point(book.ways[name].head), steps: "step" in book.ways[name] }); }
    }
    for name in book.parts.keys() {
        let part = book.parts[name];
        if "parent" in part || !("points" in part) { continue; }
        for place in part.points.keys() { this.places.push([place, point(part.points[place])]); }
    }
    this.middle = #{ x: 0.0, y: LOOK_Y, z: 0.0 };
    this.far = LOOK_FAR;
}

fn live() {
    let dt = delta_time();
    this.said_for -= dt;
    if is_action_just_pressed("lab_outside") { this.outside = !this.outside; }
    if this.outside {
        this.turned += dt * (0.12 + action_value("move_right") - action_value("move_left"));
        set_camera_position(this.middle.x + sin(this.turned) * this.far, this.middle.y + this.far * 0.12, this.middle.z + cos(this.turned) * this.far);
        set_camera_target(this.middle.x, this.middle.y, this.middle.z);
    }
    if this.climb != () { this.go_climbing(dt); return; }
    if is_action_just_pressed("lab_place") && !this.places.is_empty() {
        this.at = (this.at + 1) % this.places.len();
        let p = this.places[this.at][1];
        set_position(this.id, p.x + 0.6, p.y + STAND, p.z);
        this.say(spoken(this.places[this.at][0]));
    }
    if is_action_just_pressed("lab_climb") {
        let way = this.near_way();
        if way != () { this.climb = way; }
    }
}

// The end of a ladder within reach, as a climb from here to its other end and a step off it.
fn near_way() {
    let p = get_position(this.id);
    let best = 1.7;
    let found = ();
    for way in this.ways {
        for up in [true, false] {
            let a = if up { way.foot } else { way.head };
            let b = if up { way.head } else { way.foot };
            let d = sqrt((p.x - a.x) * (p.x - a.x) + (p.z - a.z) * (p.z - a.z));
            let rise = p.y - STAND - a.y;
            if d > best || rise > 1.2 || rise < -1.2 { continue; }
            best = d;
            let stride = if way.steps && !up { 0.0 } else { 0.55 };          // a step says itself where to stand
            let flat = max(sqrt((b.x - a.x) * (b.x - a.x) + (b.z - a.z) * (b.z - a.z)), 0.001);
            found = #{ name: way.name, up: up, along: 0.0, a: p,
                b: #{ x: b.x, y: b.y + STAND, z: b.z },
                off: #{ x: b.x + (b.x - a.x) / flat * stride, y: b.y + STAND + 0.05, z: b.z + (b.z - a.z) / flat * stride } };
        }
    }
    found
}

fn go_climbing(dt) {
    let c = this.climb;
    let far = sqrt((c.b.x - c.a.x) * (c.b.x - c.a.x) + (c.b.y - c.a.y) * (c.b.y - c.a.y) + (c.b.z - c.a.z) * (c.b.z - c.a.z));
    let t = c.along + dt * 2.6 / max(far, 0.5);
    this.climb.along = t;
    if t < 1.0 { set_position(this.id, c.a.x + (c.b.x - c.a.x) * t, c.a.y + (c.b.y - c.a.y) * t, c.a.z + (c.b.z - c.a.z) * t); return; }
    set_position(this.id, c.off.x, c.off.y, c.off.z);
    this.climb = ();
}

fn say(text) { this.said = text; this.said_for = 2.5; }

fn hear(name, data) {
    if name == "part_moves" { this.say(spoken(data.state)); }
    if name == "part_refused" { this.say("Not yet: something is in the way"); }
}

fn show() {
    let w = screen_width();
    let h = screen_height();
    let left = if this.outside { [["V", "back aboard"], ["A D", "turn"]] } else {
        [["WASD", "walk"], ["Mouse", "look"], ["E", "work what is near"], ["C", "climb"], ["T", "next place"], ["V", "from outside"]] };
    let y = h - 24.0 - left.len().to_float() * 20.0;
    for row in left {
        draw_text(24.0, y, row[0], 14.0, #{ color: [1.0, 0.82, 0.55, 1.0], shadow: [1, 1, 0, 0, 0, 0.8] });
        draw_text(84.0, y, row[1], 14.0, #{ color: [0.96, 0.94, 0.9, 1.0], shadow: [1, 1, 0, 0, 0, 0.8] });
        y += 20.0;
    }
    if this.outside { return; }
    draw_circle(w / 2.0, h / 2.0, 2.0, 1.0, 1.0, 1.0, 0.6);
    let line = h * 0.72;
    let near = find_nearest_interactable();
    if near != () { this.offer(w / 2.0, line, "E   " + near.prompt_text); line += 26.0; }
    if this.climb == () {
        let way = this.near_way();
        if way != () { this.offer(w / 2.0, line, "C   " + if way.up { "Climb up" } else { "Climb down" }); }
    }
    if this.said_for > 0.0 { this.offer(w / 2.0, h * 0.2, this.said); }
}

fn offer(x, y, text) {
    draw_text(x, y, text, 19.0, #{ color: [1.0, 0.95, 0.85, 1.0], align: "center", shadow: [1, 1, 0, 0, 0, 0.9] });
}

fn spoken(name) {
    let text = "" + name;
    text.replace("_", " ");
    text
}

fn point(v) { #{ x: v[0].to_float(), y: v[1].to_float(), z: v[2].to_float() } }
