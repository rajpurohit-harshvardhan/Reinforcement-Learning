// Checks that the browser games behave like the Python ones.
// Run: python tools/build_demo.py check && node tools/check_demo.mjs
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
await import("../docs/js/core.js");
await import("../docs/data/tables.js");
const { QTable, cartpole, mountainCar, MountainCarTrainer, Blackjack, War } = globalThis.Core;
const table = Object.fromEntries(Object.entries(globalThis.TABLES).map(([k, v]) => [k, new QTable(v)]));
const reference = JSON.parse(readFileSync(new URL("./demo_reference.json", import.meta.url)));
let failed = false;
const report = (name, bad, total, extra = "") => { failed ||= bad > 0; console.log(`${bad ? "FAIL" : "ok  "} ${name}: ${total - bad}/${total} match ${extra}`); };

const read = (path) => readFileSync(new URL(`../docs/${path}`, import.meta.url), "utf8").replaceAll("\r\n", "\n");
const links = [...read("index.html").matchAll(/(?:src|href)="([\w/]+\.(?:js|css))(?:\?v=(\w+))?"/g)];
report("version codes in index.html", links.filter(([, path, code]) => createHash("sha256").update(read(path)).digest("hex").slice(0, 8) !== code).length,
  links.length, "(if not, run: python tools/build_demo.py stamp)");

for (const [name, game] of [["cartpole", cartpole], ["mountain_car", mountainCar]]) {
  let bad = 0, drift = 0;
  for (const ref of reference[name]) {
    let state = ref.start, steps = 0;
    while (steps < game.maxSteps) { state = game.step(state, table[name].best(game.encode(state))); steps++; if (game.done(state)) break; }
    const error = Math.max(...state.map((v, i) => Math.abs(v - ref.end[i])));
    drift = Math.max(drift, error);
    if (steps !== ref.steps || error > 1e-6) bad++;
  }
  report(name, bad, reference[name].length, `(steps and final state, largest difference ${drift.toExponential(1)})`);
}

const plainRandom = (x) => (n) => { x = (x * 48271) % 2147483647; return x % n; };
let bad = 0;
for (const ref of reference.war) {
  const game = new War(plainRandom(ref.seed));
  while (game.result === null && game.rounds < game.maxRounds) game.step(table.war.best(War.encode(game.obs)));
  if (game.rounds !== ref.rounds || game.result !== ref.result || game.player.length !== ref.player) bad++;
}
report("war", bad, reference.war.length, "(rounds, result and cards left)");

let badRuns = 0, largest = 0;
for (const ref of reference.training) {
  const integers = plainRandom(ref.seed), random = { integers, random: () => integers(2147483647) / 2147483647 };
  const trainer = new MountainCarTrainer({ alpha: ref.alpha, reward: ref.reward, epsilon: (i) => ref.epsilon[i], random });
  const sameSteps = ref.steps.every((steps) => trainer.runEpisode() === steps);
  const error = Math.max(...ref.q.map((v, i) => Math.abs(v - trainer.q[i])));
  largest = Math.max(largest, error);
  if (!sameSteps || error > 1e-6) badRuns++;
}
report("mountain car training", badRuns, reference.training.length, `(400 episodes each: every episode's steps and the final table, largest difference ${largest.toExponential(1)})`);

report("blackjack policy", reference.blackjack_policy.filter(([p, d, a, action]) => table.blackjack.best(Blackjack.encode([p, d, a])) !== action).length, reference.blackjack_policy.length);
const count = { 1: 0, 0: 0, "-1": 0 }, hands = 200000, random = plainRandom(12345);
for (let i = 0; i < hands; i++) {
  const game = new Blackjack(random);
  while (game.result === null) game.step(table.blackjack.best(Blackjack.encode(game.obs)));
  count[game.result]++;
}
const [win, tie, loss] = [1, 0, -1].map((k) => (100 * count[k]) / hands);
report("blackjack results", Math.abs(win - 42.9) < 1 && Math.abs(loss - 49.2) < 1.2 ? 0 : 1, 1, `(win ${win.toFixed(1)}%, tie ${tie.toFixed(1)}%, loss ${loss.toFixed(1)}%)`);
process.exit(failed ? 1 : 0);
