/**
 * Accessible desktop/mobile navigation and mobile drawer controls.
 */
export function setActiveNavItem(targetSelector: string): void {
  const allItems = document.querySelectorAll<HTMLElement>("[data-nav-target]");
  for (const item of allItems) {
    const isMatch = item.getAttribute("data-nav-target") === targetSelector;
    item.classList.toggle("active", isMatch);
  }
}

export function initNav(): void {
  const menuButton = document.getElementById("menu-button");
  const mobileMenu = document.getElementById("mobile-menu");
  const menuBackdrop = document.getElementById("menu-backdrop");
  const menuClose = document.getElementById("menu-close");

  if (!menuButton || !mobileMenu || !menuBackdrop) {
    return;
  }

  const openMenu = (): void => {
    mobileMenu.classList.add("vis");
    menuBackdrop.classList.add("vis");
    mobileMenu.setAttribute("aria-hidden", "false");
    menuButton.setAttribute("aria-expanded", "true");
    menuClose?.focus();
  };

  const closeMenu = ({ restoreFocus = false } = {}): void => {
    if (!mobileMenu.classList.contains("vis")) {
      return;
    }
    mobileMenu.classList.remove("vis");
    menuBackdrop.classList.remove("vis");
    mobileMenu.setAttribute("aria-hidden", "true");
    menuButton.setAttribute("aria-expanded", "false");
    if (restoreFocus) {
      menuButton.focus();
    }
  };

  menuButton.addEventListener("click", openMenu);
  menuBackdrop.addEventListener("click", () =>
    closeMenu({ restoreFocus: false }),
  );
  menuClose?.addEventListener("click", () => closeMenu({ restoreFocus: true }));

  document.addEventListener("keydown", (event: KeyboardEvent) => {
    if (event.key === "Escape") {
      closeMenu({ restoreFocus: true });
    }
  });

  const navLinks = document.querySelectorAll<HTMLElement>("[data-nav-target]");
  for (const link of navLinks) {
    link.addEventListener("click", () => {
      const target = link.getAttribute("data-nav-target");
      if (target) {
        setActiveNavItem(target);
      }
      closeMenu({ restoreFocus: false });
    });
  }

  if (window.location.hash) {
    setActiveNavItem(window.location.hash);
  }
}
