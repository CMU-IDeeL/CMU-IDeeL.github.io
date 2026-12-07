import { initNav } from './nav.js';
import { initScrollSpy } from './scrollspy.js';
import { initFooterBadge } from './footer-badge.js';

document.addEventListener('DOMContentLoaded', () => {
    initNav();
    initScrollSpy();
    initFooterBadge();
});
