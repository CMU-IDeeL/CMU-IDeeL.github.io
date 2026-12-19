import { setActiveNavItem } from "./nav.ts";

const SECTION_IDS = [
  "#title",
  "#events",
  "#oh",
  "#syllabus",
  "#lectures",
  "#recitations",
  "#homework",
  "#docs-tools",
] as const;

interface TrackedSection {
  selector: string;
  element: Element;
}

/**
 * Highlight the nav item corresponding to the section currently in view.
 */
export function initScrollSpy(): void {
  const sections: TrackedSection[] = SECTION_IDS.flatMap((selector) => {
    const element = document.querySelector(selector);
    return element ? [{ selector, element }] : [];
  });

  if (sections.length === 0) {
    return;
  }

  const visibleRatios = new Map<Element, number>();

  const updateActiveFromState = (): void => {
    if (window.scrollY < 120) {
      setActiveNavItem("#title");
      return;
    }

    let bestSelector: string | null = null;
    let bestTop = Number.NEGATIVE_INFINITY;

    for (const { selector, element } of sections) {
      const isVisible = (visibleRatios.get(element) ?? 0) > 0;
      if (!isVisible) {
        continue;
      }
      const top = element.getBoundingClientRect().top;
      if (top <= 160 && top > bestTop) {
        bestTop = top;
        bestSelector = selector;
      }
    }

    if (!bestSelector) {
      for (let i = sections.length - 1; i >= 0; i--) {
        const entry = sections[i];
        if (entry && entry.element.getBoundingClientRect().top <= 160) {
          bestSelector = entry.selector;
          break;
        }
      }
    }

    if (bestSelector) {
      setActiveNavItem(bestSelector);
    }
  };

  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        visibleRatios.set(
          entry.target,
          entry.isIntersecting ? entry.intersectionRatio : 0,
        );
      }
      updateActiveFromState();
    },
    {
      rootMargin: "-80px 0px -45% 0px",
      threshold: [0, 0.1, 0.5],
    },
  );

  for (const { element } of sections) {
    observer.observe(element);
  }

  let ticking = false;
  window.addEventListener(
    "scroll",
    () => {
      if (!ticking) {
        window.requestAnimationFrame(() => {
          updateActiveFromState();
          ticking = false;
        });
        ticking = true;
      }
    },
    { passive: true },
  );

  updateActiveFromState();
}
