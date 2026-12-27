{
  "use strict";
  const { QTable, cartpole, mountainCar, MountainCarTrainer, Blackjack, War, handValue, rank, STICK, HIT, HIGHEST, LOWEST, EQUAL } = Core;
  const table = Object.fromEntries(Object.entries(TABLES).map(([name, data]) => [name, new QTable(data)]));
  const $ = (id) => document.getElementById(id);
  const css = getComputedStyle(document.documentElement);
  const color = Object.fromEntries(["left", "right", "idle", "ink", "soft", "line"].map((n) => [n, css.getPropertyValue("--" + n).trim()]));
  const el = (tag, className, text) => { const e = document.createElement(tag); if (className) e.className = className; if (text !== undefined) e.textContent = text; return e; };
  const redraw = {};     // section id -> function that repaints it

  /** Size a canvas for its box and return a context in CSS pixels. */
  function context(canvas) {
    const scale = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
    const W = Math.round(w * scale), H = Math.round(h * scale);
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    const g = canvas.getContext("2d");
    g.setTransform(scale, 0, 0, scale, 0, 0); g.clearRect(0, 0, w, h);
    return { g, w, h };
  }

  /** The agent's preferred move in each square of the table, with the current square outlined. */
  function drawGrid(canvas, { cols, rows, state, moves, mark, x, y, xTicks, yTicks, q }) {
    const { g, w, h } = context(canvas), L = 50, B = 42, cw = (w - L - 4) / cols, ch = (h - B - 4) / rows;
    g.font = '13px "Segoe UI", system-ui, sans-serif'; g.textBaseline = "middle";
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const s = state(r, c);
      g.fillStyle = q.seen(s) ? moves[q.best(s)].color : "#2b2b30";
      g.fillRect(L + c * cw + .5, 2 + r * ch + .5, cw - 1, ch - 1);
    }
    if (mark) {
      const mx = L + mark[1] * cw, my = 2 + mark[0] * ch;
      g.lineWidth = 5; g.strokeStyle = "#000"; g.strokeRect(mx, my, cw, ch);
      g.lineWidth = 3; g.strokeStyle = "#fff"; g.strokeRect(mx, my, cw, ch);
    }
    g.fillStyle = color.soft; g.textAlign = "center";
    xTicks.forEach(([c, text]) => g.fillText(text, Math.min(L + (c + .5) * cw, w - g.measureText(text).width / 2 - 1), h - 30));
    g.fillText(x, L + (w - L) / 2, h - 10);
    g.textAlign = "right"; yTicks.forEach(([r, text]) => g.fillText(text, L - 6, Math.max(2 + (r + .5) * ch, 9)));
    g.save(); g.translate(8, (h - B) / 2); g.rotate(-Math.PI / 2); g.textAlign = "center"; g.fillText(y, 0, 0); g.restore();
  }

  /** The row being read: one line per move, with the chosen one outlined. */
  function showValues(box, moves, q, state, finished) {
    const values = q.values(state), best = finished ? -1 : q.best(state);
    box.replaceChildren(...moves.map((move, i) => {
      const line = el("div", i === best ? "pick" : ""), swatch = el("i");
      swatch.style.background = move.color;
      line.append(swatch, el("span", "", move.name + (i === best ? " (agent's pick)" : "")), el("span", "", finished ? "" : String(+values[i].toPrecision(3))));
      return line;
    }));
  }

  const LEFT = { name: "Push left", color: color.left }, RIGHT = { name: "Push right", color: color.right }, COAST = { name: "Coast", color: color.idle };

  // ---------- Cartpole and Mountain Car: you and the agent, side by side ----------
  function race({ id, key, game, q, moves, stepsPerSecond, draw, grid, input, summary }) {
    let you, agent, clock = 0, last = 0, frame = 0, mode = "ready";
    const held = { left: false, right: false }, status = $(key + "-status");
    const fresh = (state) => ({ state, steps: 0, over: false, won: false });
    const agentMove = () => q.best(game.encode(agent.state));

    function reset() { const start = game.start(); you = fresh(start); agent = fresh(start); clock = 0; }
    function advance(player, action) {
      if (player.over) return;
      player.state = game.step(player.state, action); player.steps++;
      if (game.done(player.state)) { player.over = true; player.won = game === mountainCar; }
      else if (player.steps >= game.maxSteps) { player.over = true; player.won = game === cartpole; }
    }
    function paint() {
      draw($(key + "-you-view"), you, mode === "watch"); draw($(key + "-agent-view"), agent, false);
      $(key + "-you").textContent = mode === "watch" ? "sitting out" : `${you.steps} steps`;
      $(key + "-agent").textContent = `${agent.steps} steps`;
      const s = game.encode(agent.state);
      showValues($(key + "-q"), moves, q, s, agent.over); drawGrid($(key + "-grid"), { ...grid(s), moves, q });
      $(key + "-left").classList.toggle("on", held.left); $(key + "-right").classList.toggle("on", held.right);
    }
    function tick() {
      if (mode === "play") advance(you, input(held, you.steps));
      advance(agent, agentMove());
      if (agent.over && (mode === "watch" || you.over)) { status.textContent = summary(mode === "watch" ? null : you, agent); mode = "ready"; $(key + "-start").textContent = "Play again"; }
    }
    function loop(now) {
      frame = 0;
      if (mode === "ready" || $(id).hidden) { if (mode !== "ready") stop(); return paint(); }
      clock += Math.min(now - last, 100) / 1000 * stepsPerSecond * +$(key + "-speed").value; last = now;
      while (clock >= 1 && mode !== "ready") { clock--; tick(); }
      paint(); frame = requestAnimationFrame(loop);
    }
    function begin(next) { reset(); mode = next; status.textContent = ""; last = performance.now(); $(key + "-start").textContent = "Restart"; if (!frame) frame = requestAnimationFrame(loop); }
    function stop() { mode = "ready"; held.left = held.right = false; $(key + "-start").textContent = "Start"; }

    $(key + "-start").onclick = () => begin("play");
    $(key + "-watch").onclick = () => begin("watch");
    const press = (side, on) => { held[side] = on; if (on && mode === "ready" && you.steps === 0) begin("play"); else if (!frame) paint(); };
    for (const side of ["left", "right"]) {
      const b = $(`${key}-${side}`);
      b.onpointerdown = (e) => { b.setPointerCapture(e.pointerId); press(side, true); };
      b.onpointerup = b.onpointercancel = () => press(side, false);
      b.oncontextmenu = (e) => e.preventDefault();
    }
    addEventListener("keydown", (e) => {
      const side = { ArrowLeft: "left", ArrowRight: "right" }[e.key];
      if (!side || $(id).hidden || e.target.tagName === "SELECT") return;
      e.preventDefault(); if (!e.repeat) press(side, true);
    });
    addEventListener("keyup", (e) => { const side = { ArrowLeft: "left", ArrowRight: "right" }[e.key]; if (side && !$(id).hidden) press(side, false); });
    addEventListener("blur", () => { held.left = held.right = false; });
    reset(); redraw[id] = paint;
  }

  race({
    id: "cartpole", key: "cp", game: cartpole, q: table.cartpole, moves: [LEFT, RIGHT], stepsPerSecond: 50,
    input: (held, step) => (held.left === held.right ? step % 2 : held.right ? 1 : 0),
    summary: (you, agent) => {
      const a = agent.won ? "The agent balanced for all 500 steps." : `The agent lasted ${agent.steps} steps.`;
      return !you ? a : (you.won ? "You balanced for all 500 steps! " : `You lasted ${you.steps} steps. `) + a;
    },
    grid: ([a, s, p]) => ({
      rows: 23, cols: 23, state: (r, c) => [r, c, p], mark: [a, s], y: "Pole angle", x: "Rotation speed",
      xTicks: [[1, "left"], [11, "still"], [21, "right"]], yTicks: [[1, "left"], [11, "0°"], [21, "right"]],
    }),
    draw(canvas, { state: [x, , a], over, won }, off) {
      const { g, w, h } = context(canvas), scale = w / 5.2, cx = w / 2 + x * scale, track = h - 26, pole = Math.min(h * .68, 130);
      g.globalAlpha = off ? .3 : 1;
      g.fillStyle = "#8e8e8e"; g.fillRect(w / 2 - 2.4 * scale, track + 12, 4.8 * scale, 3);
      g.fillRect(w / 2 - 2.4 * scale - 3, track - 6, 3, 21); g.fillRect(w / 2 + 2.4 * scale, track - 6, 3, 21);
      g.fillStyle = "#c84848"; g.fillRect(cx - 30, track - 10, 60, 22);
      g.save(); g.translate(cx, track - 8); g.rotate(a); g.fillStyle = over && !won ? "#77777d" : "#f2f1ec"; g.fillRect(-4, -pole, 8, pole); g.restore();
      g.beginPath(); g.arc(cx, track - 8, 5, 0, 7); g.fillStyle = "#121214"; g.fill(); g.globalAlpha = 1;
    },
  });

  const carGrid = {
    rows: 20, cols: 20, state: (r, c) => [c, 19 - r], x: "Position", y: "Speed",
    xTicks: [[1, "left"], [7, "valley"], [18, "flag"]], yTicks: [[1, "right"], [10, "still"], [18, "left"]],
  };
  const hill = (p) => Math.sin(3 * p) * .45 + .55;
  race({
    id: "mountain-car", key: "mc", game: mountainCar, q: table.mountain_car, moves: [LEFT, COAST, RIGHT], stepsPerSecond: 30,
    input: (held) => (held.left === held.right ? 1 : held.right ? 2 : 0),
    summary: (you, agent) => {
      const a = agent.won ? `The agent reached the flag in ${agent.steps} steps.` : "The agent ran out of steps.";
      return !you ? a : (you.won ? `You reached the flag in ${you.steps} steps. ` : "You ran out of steps. ") + a;
    },
    grid: ([p, v]) => ({ ...carGrid, mark: [19 - v, p] }),
    draw: drawCar,
  });

  function drawCar(canvas, { state: [p] }, off) {
      const { g, w, h } = context(canvas), X = (q) => ((q + 1.2) / 1.8) * w, Y = (q) => h - 10 - hill(q) * (h - 58);
      g.globalAlpha = off ? .3 : 1;
      g.beginPath(); g.moveTo(0, h); for (let i = 0; i <= 80; i++) { const q = -1.2 + (1.8 * i) / 80; g.lineTo(X(q), Y(q)); } g.lineTo(w, h); g.fillStyle = "#a9521f"; g.fill();
      g.fillStyle = "#f2f1ec"; g.fillRect(X(.5), Y(.5) - 34, 3, 34); g.fillStyle = "#d9c94a"; g.beginPath(); g.moveTo(X(.5) + 3, Y(.5) - 34); g.lineTo(X(.5) + 25, Y(.5) - 27); g.lineTo(X(.5) + 3, Y(.5) - 20); g.fill();
      g.save(); g.translate(X(p), Y(p)); g.rotate(Math.atan2(Y(p + .01) - Y(p - .01), X(p + .01) - X(p - .01)));
      g.fillStyle = "#f2f1ec"; g.fillRect(-17, -16, 34, 10); g.fillRect(-9, -23, 18, 8); g.fillStyle = "#121214"; g.strokeStyle = "#f2f1ec"; g.lineWidth = 2;
      for (const wheel of [-10, 10]) { g.beginPath(); g.arc(wheel, -5, 5, 0, 7); g.fill(); g.stroke(); }
      g.restore(); g.globalAlpha = 1;
  }

  // ---------- Train your own Mountain Car agent ----------
  {
    const EPISODES = 10000, TEST_EVERY = 200, TEST_GAMES = 20, PER_SECOND = 500, moves = [LEFT, COAST, RIGHT];
    const explore = {
      falls: { short: "fade out", epsilon: (e) => Math.max(1 - 0.0002 * e, 0) },
      ten: { short: "10%", epsilon: () => 0.1 }, none: { short: "none", epsilon: () => 0 }, always: { short: "all", epsilon: () => 1 },
    };
    // Scores: test games won out of 100 after training, six runs each.
    const tries = [
      { name: "The report's settings", reward: "step", explore: "falls", alpha: "0.99", text: "Six runs scored 76 to 100 out of 100. Most of the progress comes once the random moves fade." },
      { name: "Reward the car for being further right", reward: "position", explore: "falls", alpha: "0.99", text: "Six runs scored 0, 0, 38, 71, 85 and 97. Reaching the flag earns nothing extra, and first the car has to back away from it." },
      { name: "No random moves", reward: "step", explore: "none", alpha: "0.5", text: "All six runs scored 100. Every step costs a point, so moves it hasn't tried look better and it tries them anyway." },
      { name: "Only random moves", reward: "step", explore: "always", alpha: "0.99", text: "All six runs scored 0. With a learning rate this high, each random move overwrites what came before." },
    ];
    let trainer = new MountainCarTrainer({ alpha: 0.99, epsilon: explore.falls.epsilon, reward: "step" });
    let settings = null, line = [], before = [], running = false, frame = 0, last = 0, due = 0, drive = null, driveClock = 0;
    const newDrive = () => ({ state: mountainCar.start(), steps: 0 });
    drive = newDrive();

    function chart() {
      const { g, w, h } = context($("tr-chart")), L = 46, R = w - 14, T = 12, B = h - 26;
      const X = (e) => L + (e / EPISODES) * (R - L), Y = (share) => B - share * (B - T);
      g.font = '13px "Segoe UI", system-ui, sans-serif'; g.textBaseline = "middle"; g.lineWidth = 1;
      g.textAlign = "right";
      for (const share of [0, .5, 1]) { g.fillStyle = color.line; g.fillRect(L, Y(share), R - L, 1); g.fillStyle = color.soft; g.fillText(share * 100 + "%", L - 6, Y(share)); }
      g.textAlign = "center"; g.fillText("0", X(0), h - 10); g.fillText("5,000", X(5000), h - 10); g.textAlign = "right"; g.fillText("10,000 attempts", R, h - 10);
      for (const [points, stroke, width] of [[before, "#77777d", 2], [line, color.ink, 3]]) {
        g.beginPath(); points.forEach(([e, share], i) => (i ? g.lineTo(X(e), Y(share)) : g.moveTo(X(e), Y(share)))); g.strokeStyle = stroke; g.lineWidth = width; g.lineJoin = "round"; g.stroke();
      }
    }
    function paint() {
      const [p, v] = mountainCar.encode(drive.state);
      drawCar($("tr-car"), drive, false); chart();
      drawGrid($("tr-grid"), { ...carGrid, moves, q: trainer, mark: [19 - v, p] });
      const share = Math.round(trainer.epsilon(Math.min(trainer.episode, EPISODES - 1)) * 100);
      $("tr-progress").textContent = settings ? `${trainer.episode.toLocaleString("en")} attempts` + (running ? `, ${share}% random moves` : "") : "";
    }
    function learn(count, deadline) {
      while (count >= 1 && trainer.episode < EPISODES && performance.now() < deadline) {
        trainer.runEpisode(); count--;
        if (trainer.episode % TEST_EVERY === 0) line.push([trainer.episode, trainer.test(TEST_GAMES) / TEST_GAMES]);
      }
      return Math.min(count, PER_SECOND / 10);      // a slow device takes longer instead of falling behind
    }
    function finish() {
      const score = trainer.test(100), row = el("tr");
      running = false; buttons();
      $("tr-status").textContent = `Finished. The agent reached the flag in ${score} of 100 test games.`;
      row.append(...[settings.reward === "step" ? "−1 per step" : "position", explore[settings.explore].short, settings.alpha, `${score} of 100`].map((t) => el("td", "", t)));
      $("tr-list").prepend(row); while ($("tr-list").children.length > 6) $("tr-list").lastChild.remove();
      $("tr-runs").hidden = false;
    }
    function buttons() {
      $("tr-go").textContent = running ? "Stop" : settings ? "Train again" : "Train"; $("tr-skip").disabled = !running;
      for (const id of ["tr-reward", "tr-explore", "tr-alpha"]) $(id).disabled = running;
    }
    function loop(now) {
      frame = 0;
      if ($("mountain-car").hidden) return;           // paused until the tab is shown again
      const seconds = Math.min(now - last, 100) / 1000; last = now;
      if (running) { due = learn(due + seconds * PER_SECOND, now + 14); if (trainer.episode >= EPISODES) finish(); }
      for (driveClock += seconds * 200; driveClock >= 1; driveClock--) {
        drive.state = mountainCar.step(drive.state, trainer.best(mountainCar.encode(drive.state)));
        if (mountainCar.done(drive.state) || ++drive.steps >= mountainCar.maxSteps) { drive = newDrive(); if (!running) { driveClock = 0; paint(); return; } }
      }
      paint(); frame = requestAnimationFrame(loop);
    }
    const wake = () => { if (!frame) { last = performance.now(); frame = requestAnimationFrame(loop); } };
    function begin() {
      settings = { reward: $("tr-reward").value, explore: $("tr-explore").value, alpha: $("tr-alpha").value };
      trainer = new MountainCarTrainer({ reward: settings.reward, alpha: +settings.alpha, epsilon: explore[settings.explore].epsilon });
      if (line.length > 1) before = line;
      line = [[0, 0]]; due = 0; drive = newDrive(); running = true; buttons();
      $("tr-status").textContent = "Training."; wake();
    }
    $("tr-go").onclick = () => { if (!running) return begin(); running = false; buttons(); $("tr-status").textContent = `Stopped after ${trainer.episode.toLocaleString("en")} attempts.`; };
    $("tr-skip").onclick = () => {
      $("tr-skip").disabled = true; $("tr-status").textContent = "Training at full speed.";
      const burst = () => { if (!running) return; learn(EPISODES, performance.now() + 40); if (trainer.episode < EPISODES) setTimeout(burst); };
      burst();
    };
    $("tr-tries").append(...tries.map((t) => {
      const b = el("button", "", t.name);
      b.onclick = () => { $("tr-reward").value = t.reward; $("tr-explore").value = t.explore; $("tr-alpha").value = t.alpha; begin(); $("train").scrollIntoView(); };
      const box = el("div"); box.append(b, el("p", "note", t.text)); return box;
    }));
    const race = redraw["mountain-car"];
    redraw["mountain-car"] = () => { race(); paint(); if (running) wake(); };
  }

  // ---------- Cards ----------
  function cardView(card) {
    if (!card) { const back = el("div", "card back"); back.setAttribute("aria-label", "Face-down card"); return back; }
    const view = el("div", "card" + ("♥♦".includes(card.suit) ? " red" : ""), card.face);
    view.append(el("span", "", card.suit)); return view;
  }

  // ---------- Blackjack ----------
  {
    const q = table.blackjack, moves = [{ name: "Stick", color: color.left }, { name: "Hit", color: color.right }];
    const tally = { You: [0, 0, 0], Agent: [0, 0, 0] };
    let game = new Blackjack(), advice = 0;
    const paint = () => {
      const over = game.result !== null, state = Blackjack.encode(game.obs), { total, ace } = handValue(game.player);
      $("bj-dealer").replaceChildren(...game.dealer.map((c, i) => cardView(i === 1 && !over ? null : c)));
      $("bj-player").replaceChildren(...game.player.map(cardView));
      $("bj-player-total").textContent = total + (ace ? " (ace counts as 11)" : "");
      $("bj-dealer-total").textContent = over ? handValue(game.dealer).total : "";
      $("bj-hit").disabled = $("bj-stick").disabled = over; $("bj-deal").disabled = !over;
      $("bj-status").textContent = over ? { 1: "You win.", 0: "It's a tie.", "-1": total > 21 ? "Over 21. You lose." : "The dealer wins." }[game.result] + ` The agent would have ${advice === HIT ? "hit" : "stuck"} on your last move.` : "Your move.";
      $("bj-tally").replaceChildren(...Object.entries(tally).map(([who, counts]) => { const tr = el("tr"); const th = el("th", "", who); th.scope = "row"; tr.append(th, ...counts.map((n) => el("td", "", n.toLocaleString("en")))); return tr; }));
      if (total <= 21) showValues($("bj-q"), moves, q, state);
      drawGrid($("bj-grid"), {
        rows: 18, cols: 10, state: (r, c) => Blackjack.encode([21 - r, c + 1, ace]), moves, q, mark: total <= 21 ? [21 - total, game.obs[1] - 1] : null,
        x: "Dealer's card", y: "Your total", xTicks: ["A", 2, 3, 4, 5, 6, 7, 8, 9, 10].map((t, i) => [i, "" + t]), yTicks: [21, 18, 15, 12, 9, 6].map((t) => [21 - t, "" + t]),
      });
      $("bj-note").textContent = `Its table for hands ${ace ? "with" : "without"} an ace counted as 11. The agent can't tell a dealer's ace from a 2, so those two columns match.`;
    };
    const move = (action) => { advice = q.best(Blackjack.encode(game.obs)); game.step(action); if (game.result !== null) tally.You[1 - game.result]++; paint(); };
    $("bj-hit").onclick = () => move(HIT); $("bj-stick").onclick = () => move(STICK);
    $("bj-deal").onclick = () => { game.deal(); paint(); };
    $("bj-auto").onclick = () => {
      for (let i = 0; i < 1000; i++) { const g = new Blackjack(); while (g.result === null) g.step(q.best(Blackjack.encode(g.obs))); tally.Agent[1 - g.result]++; }
      paint();
    };
    redraw.blackjack = paint;
  }

  // ---------- War ----------
  {
    const q = table.war, moves = [{ name: "Highest card", color: color.right }, { name: "Lowest card", color: color.left }, { name: "Equal card", color: color.idle }];
    const label = { 11: "J", 12: "Q", 13: "K", 14: "A" }, name = (r) => label[r] || "" + r;
    let game = new War(), auto = 0;
    const paint = () => {
      const [dealer, , lowest, equal] = game.obs, over = game.result !== null || game.rounds >= game.maxRounds, last = game.last;
      $("war-shown").replaceChildren(...(game.shown ? [cardView(game.shown)] : []));
      const hand = [...game.player].sort((a, b) => rank(b) - rank(a));
      $("war-hand").replaceChildren(...hand.map((c) => { const v = cardView(c); if (rank(c) === dealer) v.classList.add("match"); return v; }));
      const theirs = 52 - game.player.length;
      $("war-count").textContent = `You hold ${game.player.length}, the dealer ${theirs}. Round ${game.rounds.toLocaleString("en")}.`;
      $("war-bar").style.width = (game.player.length / 52) * 100 + "%";
      $("war-last").textContent = !last ? "Nothing played yet." : !last.played ? "You have no equal card, so nothing happened." :
        `${last.played.face}${last.played.suit} against ${last.shown.face}${last.shown.suit}: ` + (last.war ? (last.reward > 0 ? "war, and you won it." : last.reward < 0 ? "war, and you lost it." : "war, and one side ran out of cards.") : last.reward > 0 ? "you took it." : "you lost it.");
      $("war-0").disabled = $("war-1").disabled = over || !!auto; $("war-2").disabled = over || !!auto || !equal;
      $("war-auto").disabled = over; $("war-auto").textContent = auto ? "Pause the agent" : "Let the agent finish";
      $("war-status").textContent = game.result === 1 ? "You have every card. You win." : game.result === -1 ? "The dealer has every card. You lose." : over ? "Stopped at 10,000 rounds with no winner." : auto ? "The agent is playing." : "Which card will you play?";
      if (!over) showValues($("war-q"), moves, q, War.encode(game.obs));
      drawGrid($("war-grid"), {
        rows: 13, cols: 13, state: (r, c) => War.encode([c + 2, 14 - r, lowest, equal]), moves, q, mark: over ? null : [14 - game.obs[1], dealer - 2],
        x: "Dealer's card", y: "Your highest card", xTicks: [2, 5, 8, 11, 14].map((v) => [v - 2, name(v)]), yTicks: [14, 11, 8, 5, 2].map((v) => [14 - v, name(v)]),
      });
      $("war-note").textContent = over ? "" : `One layer of its table: your lowest card is ${name(lowest)}, and you ${equal ? "have" : "don't have"} an equal card.`;
    };
    const agentRounds = (n) => { while (n-- && game.result === null && game.rounds < game.maxRounds) game.step(q.best(War.encode(game.obs))); };
    const loop = () => {
      agentRounds(game.rounds < 60 ? 1 : 25);
      auto = game.result === null && game.rounds < game.maxRounds && !$("war").hidden ? setTimeout(loop, 60) : 0; paint();
    };
    [HIGHEST, LOWEST, EQUAL].forEach((a) => { $("war-" + a).onclick = () => { game.step(a); paint(); }; });
    $("war-auto").onclick = () => { if (auto) { clearTimeout(auto); auto = 0; paint(); } else loop(); };
    $("war-new").onclick = () => { clearTimeout(auto); auto = 0; game.deal(); paint(); };
    redraw.war = paint;
  }

  // ---------- One game at a time ----------
  const sections = [...document.querySelectorAll("main section")], links = [...document.querySelectorAll("nav a")];
  function show(first) {
    const id = sections.some((s) => "#" + s.id === location.hash) ? location.hash.slice(1) : "cartpole";
    sections.forEach((s) => { s.hidden = s.id !== id; if (s.hidden) s.querySelectorAll("video").forEach((v) => v.pause()); });
    links.forEach((a) => (a.hash === "#" + id ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current")));
    redraw[id]?.();
    if (!first) scrollTo(0, Math.min(scrollY, document.querySelector("nav").offsetTop));
  }
  document.documentElement.classList.add("js");
  addEventListener("hashchange", () => show(false));
  addEventListener("resize", () => redraw[sections.find((s) => !s.hidden).id]?.());
  show(true);
}
