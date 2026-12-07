function showMenu() {
    console.log("Menu Shown");
    $('.mobile-menu').addClass('vis');
    $('.menu-backdrop').addClass('vis');
    //$('#mobile-menu, #menu-backdrop').css('display', 'block');
}

function hideMenu() {
    $('.mobile-menu').removeClass('vis');
    $('.menu-backdrop').removeClass('vis');
}

$(document).on('keydown', function (e) {
    if (e.key === 'Escape') {
        hideMenu();
    }
});

$(document).ready(function () {
    $('.header-item, .m-header-item, #menu-button').attr({ tabindex: '0', role: 'button' }).on('keydown', function (e) {
        if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            $(this).trigger('click');
        }
    });
});

const estimatedHeaderHeight = 60;

// List of section IDs that correspond to nav items (in order)
const sectionIds = ['#title', '#events', '#oh', '#syllabus', '#lectures', '#recitations', '#homework', '#docs-tools'];

function setActiveNavItem(target) {
    // If we are on gallery.html, always keep Project Gallery active
    if (window.location.pathname.indexOf('gallery.html') !== -1) {
        $('.header-item').removeClass('active');
        $('.m-header-item').removeClass('active');
        $('.header-item').each(function() {
            if ($(this).attr('onclick') && $(this).attr('onclick').includes('gallery.html')) {
                $(this).addClass('active');
            }
        });
        $('.m-header-item').each(function() {
            if ($(this).attr('onclick') && $(this).attr('onclick').includes('gallery.html')) {
                $(this).addClass('active');
            }
        });
        return;
    }

    // Remove active class from all nav items
    $('.header-item').removeClass('active');
    $('.m-header-item').removeClass('active');
    
    // Find and activate the matching nav item
    $('.header-item').each(function() {
        if ($(this).attr('onclick') && $(this).attr('onclick').includes(target)) {
            $(this).addClass('active');
        }
    });
    $('.m-header-item').each(function() {
        if ($(this).attr('onclick') && $(this).attr('onclick').includes(target)) {
            $(this).addClass('active');
        }
    });
}

function toSection(target) {
    var $target = $(target);
    
    // If element doesn't exist yet (dynamically loaded content), wait for it
    if ($target.length === 0) {
        // If we are on gallery.html, redirect to index.html with the target hash
        if (window.location.pathname.indexOf('gallery.html') !== -1) {
            window.location.href = './index.html' + target;
            return;
        }
        var attempts = 0;
        var maxAttempts = 20; // Wait up to 2 seconds (20 * 100ms)
        var waitForElement = setInterval(function() {
            $target = $(target);
            attempts++;
            if ($target.length > 0) {
                clearInterval(waitForElement);
                var offset = $target.offset();
                var scrollto = offset.top - estimatedHeaderHeight;
                $('html, body').animate({scrollTop:scrollto}, 100);
                setActiveNavItem(target);
            } else if (attempts >= maxAttempts) {
                clearInterval(waitForElement);
                console.warn('Element not found: ' + target);
            }
        }, 100);
    } else {
        var offset = $target.offset();
        var scrollto = offset.top - estimatedHeaderHeight;
        $('html, body').animate({scrollTop:scrollto}, 100);
        setActiveNavItem(target);
    }
}

function mobileToSection(target) {
    hideMenu();
    toSection(target);
}

function showChat() {
  var chatBox = document.getElementById("chatBox");
  chatBox.classList.toggle("show");
}

// Scroll spy: highlight nav item based on scroll position
$(document).ready(function() {
    // Only run scroll spy on the main page (not gallery.html)
    if (window.location.pathname.indexOf('gallery.html') === -1) {
        $(window).on('scroll', function() {
            var scrollPos = $(window).scrollTop() + estimatedHeaderHeight + 50; // offset for better UX
            var currentSection = null;
            
            // Find the current section based on scroll position
            for (var i = sectionIds.length - 1; i >= 0; i--) {
                var section = $(sectionIds[i]);
                if (section.length && section.offset().top <= scrollPos) {
                    currentSection = sectionIds[i];
                    break;
                }
            }
            
            // Default to first section if at top
            if (!currentSection && scrollPos < 200) {
                currentSection = '#title';
            }
            
            if (currentSection) {
                setActiveNavItem(currentSection);
            }
        });
        
        // Set initial active state
        setActiveNavItem('#title');
    } else {
        // We are on gallery.html
        setActiveNavItem('gallery.html');
    }
    
    // Check if hash is present and scroll to it on load
    if (window.location.hash) {
        toSection(window.location.hash);
    }

    // Keep "Supported by Google" in the bottom-right corner.
    // Lift it only when the red footer actually overlaps that corner.
    var $supportedBy = $('.supported-by');
    var $footer = $('footer');
    if ($supportedBy.length && $footer.length) {
        function positionSupportedBy() {
            var footerOffset = $footer.offset();
            if (!footerOffset) {
                return;
            }
            var winHeight = $(window).height();
            var scrollTop = $(window).scrollTop();
            var docHeight = $(document).height();
            var footerTop = footerOffset.top;

            // Sections are loaded asynchronously, so on first paint the footer
            // sits in the middle of the viewport. Do not lift the badge then.
            if (docHeight <= winHeight + 100) {
                $supportedBy.css('bottom', '20px');
                return;
            }

            var overlap = scrollTop + winHeight - footerTop;
            $supportedBy.css('bottom', (overlap > 0 ? overlap + 20 : 20) + 'px');
        }
        $(window).on('scroll resize load', positionSupportedBy);
        $(document).on('ajaxStop', positionSupportedBy);
        positionSupportedBy();
    }
});
