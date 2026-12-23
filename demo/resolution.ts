// Fewer pixels on a machine that cannot keep up. While pictures come slower than SLOW, the drawing
// resolution goes down level by level; the finest level that is about as fast as the best one stays.
// If no level is faster, the pixels are not what holds it back (a display or browser that stops at
// 30 pictures per second, a busy processor), and full resolution stays for good. A machine that keeps
// up is never touched, and neither is the rope's physics.
export const LEVELS = [1, 0.85, 0.7, 0.55];
const SLOW = 21;          // ms between pictures, about 48 per second
const GOOD = 18.5;        // ms: no need to go further down
const MIN_RATIO = 0.7;    // drawn pixels per CSS pixel, at least
const WATCH = 2000, TRY = 900, SETTLE = 200;   // ms watched before acting, per level tried, and left out after a change
const BREAK = 250;        // ms: a longer gap is a loading scene or a hidden page, not a slow picture

export class AutoResolution {
  private level = 0;
  private gaps: number[] = [];
  private last = -1; private from = 0;     // time of the last picture; the window opens here
  private tried: number[] = [];            // median gap of each level tried, while trying
  private trying = false; private off = false;

  /** full: the display's own pixel ratio; set: applies a ratio to the renderer. */
  constructor(private full: () => number, private set: (ratio: number) => void) {}

  /** share of the full resolution per side */
  get scale() { return LEVELS[this.level]; }

  /** A new scene or window size: watch it from the start, `ms` later. */
  restart(now: number, ms = 3000) { this.gaps.length = 0; this.from = now + ms; this.last = -1; if (this.trying) this.settle(now); }

  /** Once per picture. */
  frame(now: number) {
    const gap = this.last < 0 ? 0 : now - this.last;
    this.last = now;
    if (this.off || now < this.from) return;
    if (gap > BREAK) { this.gaps.length = 0; this.from = now + SETTLE; return; }
    if (gap > 0) this.gaps.push(gap);
    if (now - this.from < (this.trying ? TRY : WATCH) || this.gaps.length < 12) return;
    const m = this.gaps.sort((a, b) => a - b)[this.gaps.length >> 1];
    this.gaps = []; this.from = now;
    if (!this.trying) {
      if (m <= SLOW || !this.lower(this.level)) return;
      this.trying = true; this.tried = []; this.tried[this.level] = m;
      this.go(this.level + 1, now);
      return;
    }
    this.tried[this.level] = m;
    if (m > GOOD && this.lower(this.level)) this.go(this.level + 1, now);
    else this.settle(now);
  }

  private lower(l: number) { return l + 1 < LEVELS.length && LEVELS[l + 1] * this.full() >= MIN_RATIO; }

  private settle(now: number) {
    this.trying = false;
    const first = this.tried.findIndex((m) => m !== undefined);
    const best = Math.min(...this.tried.filter((m) => m !== undefined));
    // no gain worth the lost sharpness: back, and leave it if even the full resolution is the same
    if (best > 0.87 * this.tried[first]) { this.go(first, now); this.off = true; return; }
    this.go(this.tried.findIndex((m) => m !== undefined && m <= 1.08 * best), now);
  }

  private go(l: number, now: number) {
    this.gaps = []; this.from = now + SETTLE;
    if (l === this.level) return;
    this.level = l;
    this.set(this.full() * this.scale);
  }
}
