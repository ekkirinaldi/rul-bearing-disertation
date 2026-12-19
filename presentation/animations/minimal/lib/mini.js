/* Minimal 2D toolkit for the sidang explainers: SVG line art on white, one
   GSAP timeline. A scene builds its shapes with M.el, animates on M.tl, and
   ends with M.done(). Motion that must follow the clock exactly (rotation,
   signals) goes through M.clock(fn): fn(t) is called with the time in seconds. */
window.M = (function () {
  const NS = 'http://www.w3.org/2000/svg';
  const gsap = window.gsap;
  const root = document.getElementById('root');
  const DUR = parseFloat(root.dataset.duration);
  const svg = document.querySelector('svg');
  const tl = gsap.timeline({ paused: true });
  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) { if (k === 'text') e.textContent = attrs[k]; else e.setAttribute(k, attrs[k]); }
    (parent || svg).appendChild(e);
    return e;
  }
  const g = (attrs, parent) => el('g', attrs, parent);
  const text = (x, y, s, cls, parent, anchor) => el('text', { x, y, class: cls || '', 'text-anchor': anchor || 'start', text: s }, parent);
  const id = (decimals) => (x) => x.toLocaleString('id-ID', { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  // stroke draws itself from its start
  function draw(e, at, dur, ease) {
    const L = e.getTotalLength ? e.getTotalLength() : 1000;
    e.setAttribute('stroke-dasharray', L); e.setAttribute('stroke-dashoffset', L);
    tl.to(e, { attr: { 'stroke-dashoffset': 0 }, duration: dur || .6, ease: ease || 'power2.inOut' }, at);
    return e;
  }
  const show = (e, at, dur) => { gsap.set(e, { opacity: 0 }); tl.to(e, { opacity: 1, duration: dur || .4 }, at); return e; };
  const hide = (e, at, dur) => { tl.to(e, { opacity: 0, duration: dur || .3 }, at); return e; };
  // pop: scale in from the element's own centre
  function pop(e, at, dur) {
    gsap.set(e, { opacity: 0, scale: .6, transformOrigin: '50% 50%' });
    tl.to(e, { opacity: 1, scale: 1, duration: dur || .45, ease: 'back.out(1.8)' }, at); return e;
  }
  function captions(list) {                       // [[from, to, text], ...]
    const cap = document.getElementById('cap');
    list.forEach(([a, b, s]) => {
      const sp = document.createElement('span'); sp.textContent = s; cap.appendChild(sp);
      tl.fromTo(sp, { opacity: 0, y: 14 }, { opacity: 1, y: 0, duration: .35, ease: 'power2.out' }, a);
      if (b < DUR - .05) tl.to(sp, { opacity: 0, duration: .25 }, b - .25);
    });
  }
  function clock(fn) {
    const st = { t: 0 };
    fn(0);
    tl.to(st, { t: DUR, duration: DUR, ease: 'none', onUpdate: () => fn(st.t) }, 0);
  }
  // counts a text node from a to b
  function count(e, a, b, at, dur, fmt) {
    const st = { v: a }; e.textContent = fmt(a);
    tl.to(st, { v: b, duration: dur, ease: 'power1.inOut', onUpdate: () => { e.textContent = fmt(st.v); } }, at);
  }
  function done() {
    tl.set({}, {}, DUR);
    window.__timelines = window.__timelines || {};
    window.__timelines.main = tl;
  }
  const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  const smooth = (x) => { x = clamp(x, 0, 1); return x * x * (3 - 2 * x); };
  let seed = 7;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  return { tl, svg, el, g, text, id, draw, show, hide, pop, captions, clock, count, done, clamp, smooth, rnd, DUR, gsap };
})();
