/*!
 * Light/dark mode: follows the system setting unless the nav bar toggle has picked
 * one.  The choice is kept in localStorage and applied here, in the <head>, before
 * the page is drawn, so that a picked mode never flashes the other one first.
 * The colours themselves are in css/theme.css.
 */
(function () {
    'use strict';

    var KEY = 'theme';
    var root = document.documentElement;
    var systemDark = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
    var ICONS = { auto: 'fa-adjust', light: 'fa-sun-o', dark: 'fa-moon-o' };
    var NAMES = { auto: 'Automatic', light: 'Light', dark: 'Dark' };

    function saved() {
        try {
            var value = window.localStorage.getItem(KEY);
            return value === 'light' || value === 'dark' ? value : 'auto';
        } catch (err) {
            return 'auto';  // storage blocked: just follow the system
        }
    }

    function system() {
        return systemDark && systemDark.matches ? 'dark' : 'light';
    }

    function apply(choice) {
        if (choice === 'auto') root.removeAttribute('data-theme');
        else root.setAttribute('data-theme', choice);
    }

    var current = saved();
    apply(current);

    // The first click always flips what is on screen; the third returns to the system setting.
    function next(choice) {
        var other = system() === 'dark' ? 'light' : 'dark';
        if (choice === 'auto') return other;
        if (choice === other) return system();
        return 'auto';
    }

    function label(choice) {
        return 'Theme: ' + NAMES[choice] + (choice === 'auto' ? ' (' + system() + ')' : '');
    }

    function show() {
        var buttons = document.querySelectorAll('.theme-toggle');
        for (var i = 0; i < buttons.length; i++) {
            var button = buttons[i];
            var icon = button.querySelector('.fa');
            var text = button.querySelector('.theme-toggle-label');
            if (icon) icon.className = 'fa ' + ICONS[current];
            if (text) text.textContent = label(current);
            button.title = label(current);
            button.setAttribute('aria-label', label(current) + '. Switch to ' + NAMES[next(current)].toLowerCase() + '.');
        }
    }

    function choose(choice) {
        current = choice;
        try {
            if (choice === 'auto') window.localStorage.removeItem(KEY);
            else window.localStorage.setItem(KEY, choice);
        } catch (err) {
            // storage blocked: the choice lasts for this page only
        }
        apply(choice);
        show();
    }

    document.addEventListener('DOMContentLoaded', function () {
        show();
        document.addEventListener('click', function (e) {
            var button = e.target.closest ? e.target.closest('.theme-toggle') : null;
            if (button) choose(next(current));
        });
    });

    // the system setting changed, or another tab picked a mode
    if (systemDark) {
        var refresh = function () {
            if (current === 'auto') show();
        };
        if (systemDark.addEventListener) systemDark.addEventListener('change', refresh);
        else if (systemDark.addListener) systemDark.addListener(refresh);
    }
    window.addEventListener('storage', function (e) {
        if (e.key !== KEY && e.key !== null) return;
        current = saved();
        apply(current);
        show();
    });
})();
