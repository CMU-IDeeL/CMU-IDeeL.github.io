import { setActiveNavItem } from './nav.js';

const SECTION_IDS = [
    '#title',
    '#events',
    '#oh',
    '#syllabus',
    '#lectures',
    '#recitations',
    '#homework',
    '#docs-tools',
];

/**
 * Highlight the nav item corresponding to the section currently in view.
 */
export function initScrollSpy() {
    const sections = SECTION_IDS
        .map((selector) => ({
            selector,
            element: document.querySelector(selector),
        }))
        .filter((entry) => entry.element !== null);

    if (sections.length === 0) {
        return;
    }

    const visibleRatios = new Map();

    const updateActiveFromState = () => {
        if (window.scrollY < 120) {
            setActiveNavItem('#title');
            return;
        }

        let bestSelector = null;
        let bestTop = -Infinity;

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
                const { selector, element } = sections[i];
                if (element.getBoundingClientRect().top <= 160) {
                    bestSelector = selector;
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
                visibleRatios.set(entry.target, entry.isIntersecting ? entry.intersectionRatio : 0);
            }
            updateActiveFromState();
        },
        {
            rootMargin: '-80px 0px -45% 0px',
            threshold: [0, 0.1, 0.5],
        }
    );

    for (const { element } of sections) {
        observer.observe(element);
    }

    let ticking = false;
    window.addEventListener(
        'scroll',
        () => {
            if (!ticking) {
                window.requestAnimationFrame(() => {
                    updateActiveFromState();
                    ticking = false;
                });
                ticking = true;
            }
        },
        { passive: true }
    );

    updateActiveFromState();
}
