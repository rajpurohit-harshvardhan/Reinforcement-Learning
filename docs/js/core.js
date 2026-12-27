/* Game logic and Q-table lookup, with no page code, so tools/check_demo.mjs can run it in Node.
   The games mirror Gymnasium 1.0 (Cartpole, Mountain Car, Blackjack) and envs/war.py. */
(function (root) {
  "use strict";

  // ---------- Q-tables ----------
  const linspace = (a, b, n) => Array.from({ length: n }, (_, i) => (i === n - 1 ? b : a + i * ((b - a) / (n - 1))));
  /** np.digitize(x, bins): how many edges are <= x */
  const digitize = (x, bins) => { let i = 0; while (i < bins.length && bins[i] <= x) i++; return i; };
  const argmax = (v) => { let best = 0; for (let i = 1; i < v.length; i++) if (v[i] > v[best]) best = i; return best; };

  class QTable {
    constructor({ shape, rows }) { this.shape = shape; this.rows = rows; this.actions = shape[shape.length - 1]; }
    values(state) {
      let index = 0;
      state.forEach((s, d) => { index = index * this.shape[d] + s; });
      return this.rows[index] || new Array(this.actions).fill(0);
    }
    seen(state) { return this.values(state).some((v) => v !== 0); }
    best(state) { return argmax(this.values(state)); }
  }

  // ---------- Cartpole ----------
  const DEG = 180 / Math.PI;
  const cartpole = {
    angle: linspace(-12, 12, 22), spin: linspace(-4, 4, 22), position: linspace(-4, 4, 10),
    maxSteps: 500,
    start: (rand = Math.random) => [0, 0, 0, 0].map(() => rand() * 0.1 - 0.05),
    step([x, v, a, w], action) {
      const force = action === 1 ? 10 : -10, cos = Math.cos(a), sin = Math.sin(a);
      const mass = 0.1 + 1.0, half = 0.5, poleMoment = 0.1 * half;
      const temp = (force + poleMoment * (w * w) * sin) / mass;
      const angular = (9.8 * sin - cos * temp) / (half * (4 / 3 - (0.1 * (cos * cos)) / mass));
      const linear = temp - (poleMoment * angular * cos) / mass;
      return [x + 0.02 * v, v + 0.02 * linear, a + 0.02 * w, w + 0.02 * angular];
    },
    done: ([x, , a]) => Math.abs(x) > 2.4 || Math.abs(a) > (12 * 2 * Math.PI) / 360,
    encode([x, , a, w]) {   // Gymnasium hands the agent 32-bit numbers
      return [digitize(Math.fround(a) * DEG, this.angle), digitize(Math.fround(w), this.spin), digitize(Math.fround(x), this.position)];
    },
  };

  // ---------- Mountain Car ----------
  const mountainCar = {
    position: linspace(-1.2, 0.6, 20).slice(0, -1), velocity: linspace(-0.07, 0.07, 20).slice(0, -1),
    maxSteps: 1000,
    start: (rand = Math.random) => [rand() * 0.2 - 0.6, 0],
    step([p, v], action) {
      v += (action - 1) * 0.001 + Math.cos(3 * p) * -0.0025;
      v = Math.min(Math.max(v, -0.07), 0.07);
      p = Math.min(Math.max(p + v, -1.2), 0.6);
      if (p === -1.2 && v < 0) v = 0;
      return [p, v];
    },
    done: ([p]) => p >= 0.5,
    encode([p, v]) { return [digitize(Math.fround(p), this.position), digitize(Math.fround(v), this.velocity)]; },
  };

  // ---------- Training: common/sarsa.py on Mountain Car ----------
  const REWARDS = {
    step: () => -1,
    position: (p) => Math.trunc(Math.fround(p) * 10) / 10,   // the original script's reward
  };
  const plainMath = { random: Math.random, integers: (n) => Math.floor(Math.random() * n) };
  class MountainCarTrainer {
    /** epsilon(episode) is the share of random moves; reward is a key of REWARDS. */
    constructor({ alpha, epsilon, reward, gamma = 0.99, random = plainMath }) {
      Object.assign(this, { alpha, epsilon, gamma, random, reward: REWARDS[reward] });
      this.shape = [20, 20, 3]; this.actions = 3; this.episode = 0;
      this.q = new Float64Array(20 * 20 * 3);
    }
    row(state) { const [p, v] = mountainCar.encode(state); return (p * 20 + v) * 3; }
    bestAt(row) { const q = this.q; let a = q[row + 1] > q[row] ? 1 : 0; if (q[row + 2] > q[row + a]) a = 2; return a; }
    choose(row, epsilon) { return this.random.random() < epsilon ? this.random.integers(3) : this.bestAt(row); }
    // the same interface as QTable, so the page can draw a table while it is being learned
    values([p, v]) { const row = (p * 20 + v) * 3; return Array.from(this.q.subarray(row, row + 3)); }
    seen(state) { return this.values(state).some((x) => x !== 0); }
    best([p, v]) { return this.bestAt((p * 20 + v) * 3); }

    /** One training episode. Returns its number of steps. */
    runEpisode() {
      const { q, alpha, gamma } = this, epsilon = this.epsilon(this.episode++);
      let state = mountainCar.start(this.random.random), row = this.row(state), action = this.choose(row, epsilon), steps = 0;
      while (steps < mountainCar.maxSteps) {
        state = mountainCar.step(state, action); steps++;
        const done = mountainCar.done(state), nextRow = this.row(state), nextAction = this.choose(nextRow, epsilon);
        const future = done ? 0 : gamma * q[nextRow + nextAction];
        q[row + action] += alpha * (this.reward(state[0]) + future - q[row + action]);
        row = nextRow; action = nextAction;
        if (done) break;
      }
      return steps;
    }
    /** Play without random moves from evenly spread starts. Returns how many games reach the flag. */
    test(games) {
      let wins = 0;
      for (let i = 0; i < games; i++) {
        let state = [-0.6 + (0.2 * (i + 0.5)) / games, 0];
        for (let s = 0; s < mountainCar.maxSteps; s++) {
          state = mountainCar.step(state, this.bestAt(this.row(state)));
          if (mountainCar.done(state)) { wins++; break; }
        }
      }
      return wins;
    }
  }

  // ---------- Cards ----------
  const SUITS = ["♥", "♦", "♠", "♣"];
  const FACES = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "A", "J", "Q", "K"];
  const randomInt = (n) => Math.floor(Math.random() * n);

  // ---------- Blackjack: Gymnasium's rules, with cards drawn from an endless deck ----------
  const STICK = 0, HIT = 1;
  const pip = (card) => (card.face === "A" ? 1 : /[JQK]/.test(card.face) ? 10 : +card.face);
  const handValue = (cards) => {
    const total = cards.reduce((sum, c) => sum + pip(c), 0);
    return cards.some((c) => c.face === "A") && total + 10 <= 21 ? { total: total + 10, ace: 1 } : { total, ace: 0 };
  };
  const isNatural = (cards) => cards.length === 2 && handValue(cards).total === 21;
  class Blackjack {
    constructor(int = randomInt) { this.int = int; this.deal(); }
    draw() { return { face: FACES[this.int(13)], suit: SUITS[this.int(4)] }; }
    deal() {
      this.player = [this.draw(), this.draw()];
      this.dealer = [this.draw(), this.draw()];
      this.result = null;       // 1 win, 0 tie, -1 loss
    }
    get obs() { const { total, ace } = handValue(this.player); return [total, pip(this.dealer[0]), ace]; }
    step(action) {
      if (action === HIT) {
        this.player.push(this.draw());
        if (handValue(this.player).total > 21) this.result = -1;
      } else {
        while (handValue(this.dealer).total < 17) this.dealer.push(this.draw());
        const ours = handValue(this.player).total, theirs = handValue(this.dealer).total;
        this.result = theirs > 21 ? 1 : Math.sign(ours - theirs);
        if (isNatural(this.player) && !isNatural(this.dealer)) this.result = 1;
      }
    }
    /** A dealer's ace (1) shares row 0 with a 2, as in the original agent. */
    static encode([total, dealer, ace]) { return [Math.max(total - 4, 0), Math.max(dealer - 2, 0), ace]; }
  }

  // ---------- War: envs/war.py ----------
  const HIGHEST = 0, LOWEST = 1, EQUAL = 2;
  const rank = (card) => ({ J: 11, Q: 12, K: 13, A: 14 }[card.face] || +card.face);
  class War {
    constructor(int = randomInt) { this.int = int; this.maxRounds = 10000; this.deal(); }
    deal() {
      const deck = FACES.flatMap((face) => SUITS.map((suit) => ({ face, suit })));
      for (let i = deck.length - 1; i > 0; i--) { const j = this.int(i + 1); [deck[i], deck[j]] = [deck[j], deck[i]]; }
      this.player = deck.filter((_, i) => i % 2 === 0);
      this.dealer = deck.filter((_, i) => i % 2 === 1);
      this.shown = this.dealer.pop();
      this.rounds = 0; this.result = null; this.last = null;
    }
    index(action) {
      const hand = this.player.map(rank);
      if (action === HIGHEST) return hand.indexOf(Math.max(...hand));
      if (action === LOWEST) return hand.indexOf(Math.min(...hand));
      return this.shown ? hand.lastIndexOf(rank(this.shown)) : -1;
    }
    get obs() {
      const hand = this.player.map(rank);
      return [this.shown ? rank(this.shown) : 0, hand.length ? Math.max(...hand) : 0, hand.length ? Math.min(...hand) : 0, this.index(EQUAL) >= 0 ? 1 : 0];
    }
    war(stake, depth = 0) {
      if (depth > 10) return 0;
      if (this.dealer.length < 3) { this.player.push(...this.dealer, ...stake); this.dealer = []; return 0; }
      if (this.player.length < 3) { this.dealer.push(...this.player, ...stake); this.player = []; return 0; }
      const theirs = this.dealer.splice(this.int(this.dealer.length), 1)[0];
      const ours = this.player.splice(this.int(this.player.length), 1)[0];
      stake.push(...this.dealer.splice(0, 2), theirs, ...this.player.splice(0, 2), ours);
      if (rank(theirs) === rank(ours)) return this.war(stake, depth + 1);
      const won = rank(ours) > rank(theirs);
      (won ? this.player : this.dealer).push(...stake);
      return won ? 5 : -5;
    }
    step(action) {
      this.rounds++;
      const i = this.index(action), shown = this.shown;
      if (i < 0) { this.last = { shown, played: null, reward: -2 }; return -2; }
      const played = this.player[i], ours = rank(played), theirs = rank(shown);
      let reward;
      if (theirs > ours) { this.dealer.push(shown, ...this.player.splice(i, 1)); reward = -1; }
      else if (theirs < ours) { this.player.push(shown); reward = 1; }
      else reward = this.war([shown, ...this.player.splice(i, 1)]);
      this.last = { shown, played, reward, war: ours === theirs };
      this.shown = this.dealer.length ? this.dealer.pop() : null;
      if (!this.player.length || !this.dealer.length) this.result = this.dealer.length ? -1 : 1;
      return this.result ? this.result * 10 : reward;
    }
    static encode([dealer, highest, lowest, equal]) { return [dealer, highest, lowest, equal + 1]; }
  }

  root.Core = { QTable, linspace, digitize, argmax, cartpole, mountainCar, MountainCarTrainer, Blackjack, War, handValue, rank, pip, STICK, HIT, HIGHEST, LOWEST, EQUAL };
})(typeof globalThis !== "undefined" ? globalThis : this);
