// drag handles on the edges of the side panels. each sets one width, kept between a
// minimum and a maximum and remembered for next time. arrow keys move it too, and a
// double-click puts it back

const STEP = 16;

export function splitter(container, handle, { name, side, min, max }) {
  const key = `width:${name}`;
  const set = (px) => {
    const w = Math.round(Math.min(max, Math.max(min, px)));
    container.style.setProperty(`--${name}`, `${w}px`);
    handle.setAttribute("aria-valuenow", String(w));
    return w;
  };
  const current = () => {
    const box = container.getBoundingClientRect();
    const h = handle.getBoundingClientRect();
    const mid = h.left + h.width / 2;
    return side === "left" ? mid - box.left : box.right - mid;
  };
  handle.setAttribute("role", "separator");
  handle.setAttribute("aria-orientation", "vertical");
  handle.setAttribute("aria-valuemin", String(min));
  handle.setAttribute("aria-valuemax", String(max));
  handle.tabIndex = 0;
  const saved = Number(localStorage.getItem(key));
  if (saved) set(saved);

  handle.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    handle.setPointerCapture(event.pointerId);
    document.body.classList.add("resizing");
    const box = container.getBoundingClientRect();
    const move = (e) => set(side === "left" ? e.clientX - box.left : box.right - e.clientX);
    const stop = () => {
      handle.removeEventListener("pointermove", move);
      document.body.classList.remove("resizing");
      localStorage.setItem(key, String(Math.round(current())));
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", stop, { once: true });
    handle.addEventListener("pointercancel", stop, { once: true });
  });
  handle.addEventListener("keydown", (event) => {
    const grow = side === "left" ? 1 : -1;
    const by = { ArrowRight: STEP * grow, ArrowLeft: -STEP * grow }[event.key];
    let w;
    if (by) w = set(current() + by);
    else if (event.key === "Home") w = set(min);
    else if (event.key === "End") w = set(max);
    else return;
    event.preventDefault();
    localStorage.setItem(key, String(w));
  });
  handle.addEventListener("dblclick", () => {
    container.style.removeProperty(`--${name}`);
    localStorage.removeItem(key);
  });
}
