/**
 * Lazy-load Google Calendar iframes when they approach the viewport.
 */
export function initCalendars(): void {
  const frames = document.querySelectorAll<HTMLIFrameElement>(
    "iframe.calendar-frame[data-src]",
  );
  if (frames.length === 0) {
    return;
  }

  const hydrate = (frame: HTMLIFrameElement): void => {
    const src = frame.getAttribute("data-src");
    if (src && !frame.getAttribute("src")) {
      frame.setAttribute("src", src);
      frame.removeAttribute("data-src");
    }
  };

  if (!("IntersectionObserver" in window)) {
    for (const frame of frames) {
      hydrate(frame);
    }
    return;
  }

  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          hydrate(entry.target as HTMLIFrameElement);
          observer.unobserve(entry.target);
        }
      }
    },
    { rootMargin: "300px 0px" },
  );

  for (const frame of frames) {
    observer.observe(frame);
  }
}
