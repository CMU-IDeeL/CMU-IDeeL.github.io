/**
 * Keep the "Supported by Google" badge in the bottom-right corner,
 * lifting it smoothly when the footer enters the viewport.
 */
export function initFooterBadge(): void {
  const badge = document.querySelector<HTMLElement>(".supported-by");
  const footer = document.querySelector("footer");

  if (!badge || !footer) {
    return;
  }

  const baseOffset = 20;
  let rafId: number | null = null;

  const updatePosition = (): void => {
    rafId = null;
    const winHeight = window.innerHeight;
    const docHeight = document.documentElement.scrollHeight;

    if (docHeight <= winHeight + 100) {
      badge.style.bottom = `${baseOffset}px`;
      return;
    }

    const footerTop = footer.getBoundingClientRect().top;
    const overlap = winHeight - footerTop;
    badge.style.bottom = `${overlap > 0 ? overlap + baseOffset : baseOffset}px`;
  };

  const scheduleUpdate = (): void => {
    if (rafId === null) {
      rafId = window.requestAnimationFrame(updatePosition);
    }
  };

  window.addEventListener("scroll", scheduleUpdate, { passive: true });
  window.addEventListener("resize", scheduleUpdate, { passive: true });

  if ("ResizeObserver" in window) {
    const resizeObserver = new ResizeObserver(scheduleUpdate);
    resizeObserver.observe(document.body);
  }

  updatePosition();
}
