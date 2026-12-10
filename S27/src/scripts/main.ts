import { initCalendars } from "./calendars.ts";
import { initFooterBadge } from "./footer-badge.ts";
import { initNav } from "./nav.ts";
import { initScrollSpy } from "./scrollspy.ts";

function boot(): void {
  initNav();
  initScrollSpy();
  initFooterBadge();
  initCalendars();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", boot);
} else {
  boot();
}
