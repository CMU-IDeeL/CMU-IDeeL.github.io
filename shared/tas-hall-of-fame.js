/**
 * Modern ES2024+ interactivity for the TA Hall of Fame:
 * - Accessible mobile navigation drawer
 * - Instant client-side TA & semester search filter
 * - Semester quick-jump pills
 */

function initMobileMenu() {
    const menuButton = document.getElementById('menu-button');
    const mobileMenu = document.getElementById('mobile-menu');
    const menuBackdrop = document.getElementById('menu-backdrop');
    const menuClose = document.getElementById('menu-close');

    if (!menuButton || !mobileMenu || !menuBackdrop) {
        return;
    }

    const openMenu = () => {
        mobileMenu.classList.add('vis');
        menuBackdrop.classList.add('vis');
        mobileMenu.setAttribute('aria-hidden', 'false');
        menuButton.setAttribute('aria-expanded', 'true');
        if (menuClose) {
            menuClose.focus();
        }
    };

    const closeMenu = ({ restoreFocus = false } = {}) => {
        if (!mobileMenu.classList.contains('vis')) {
            return;
        }
        mobileMenu.classList.remove('vis');
        menuBackdrop.classList.remove('vis');
        mobileMenu.setAttribute('aria-hidden', 'true');
        menuButton.setAttribute('aria-expanded', 'false');
        if (restoreFocus) {
            menuButton.focus();
        }
    };

    menuButton.addEventListener('click', openMenu);
    menuBackdrop.addEventListener('click', () => closeMenu({ restoreFocus: false }));
    if (menuClose) {
        menuClose.addEventListener('click', () => closeMenu({ restoreFocus: true }));
    }

    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape') {
            closeMenu({ restoreFocus: true });
        }
    });
}

function initSemesterPillsAndSearch() {
    const sections = Array.from(document.querySelectorAll('.semester-section'));
    const pillsContainer = document.getElementById('hof-jump-pills');
    const searchInput = document.getElementById('ta-search');
    const clearButton = document.getElementById('ta-search-clear');
    const statusEl = document.getElementById('ta-search-status');
    const emptyEl = document.getElementById('hof-empty');

    if (pillsContainer) {
        for (const section of sections) {
            const heading = section.querySelector('h3');
            if (!heading) {
                continue;
            }
            const label = heading.textContent.trim();
            const slug = label.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
            section.id = slug;

            const pill = document.createElement('a');
            pill.className = 'hof-pill';
            pill.href = `#${slug}`;
            pill.textContent = label;
            pillsContainer.appendChild(pill);
        }
    }

    if (!searchInput) {
        return;
    }

    const totalTAs = sections.reduce((sum, sec) => sum + sec.querySelectorAll('li').length, 0);

    const applyFilter = () => {
        const query = searchInput.value.trim().toLowerCase();
        let visibleTAs = 0;
        let visibleSections = 0;

        for (const section of sections) {
            const headingText = (section.querySelector('h3')?.textContent ?? '').toLowerCase();
            const semesterMatches = query !== '' && headingText.includes(query);
            const items = Array.from(section.querySelectorAll('li'));
            let sectionMatches = 0;

            for (const item of items) {
                const match = query === '' || semesterMatches || item.textContent.toLowerCase().includes(query);
                item.hidden = !match;
                if (match) {
                    sectionMatches += 1;
                    visibleTAs += 1;
                }
            }

            const showSection = query === '' || sectionMatches > 0;
            section.hidden = !showSection;
            if (showSection) {
                visibleSections += 1;
            }
        }

        if (statusEl) {
            statusEl.textContent =
                query === ''
                    ? `Showing all ${totalTAs} TA entries across ${sections.length} semesters`
                    : `${visibleTAs} matching TA ${visibleTAs === 1 ? 'entry' : 'entries'} in ${visibleSections} ${visibleSections === 1 ? 'semester' : 'semesters'}`;
        }

        if (emptyEl) {
            emptyEl.hidden = visibleSections > 0;
        }
    };

    searchInput.addEventListener('input', applyFilter);
    if (clearButton) {
        clearButton.addEventListener('click', () => {
            searchInput.value = '';
            applyFilter();
            searchInput.focus();
        });
    }

    applyFilter();
}

document.addEventListener('DOMContentLoaded', () => {
    initMobileMenu();
    initSemesterPillsAndSearch();
});
