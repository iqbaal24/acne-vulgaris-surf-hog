/* AcneVision — small interaction layer: scroll reveal, number counters, hero video controls. */
(function () {
  "use strict";

  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------- Scroll reveal ---------- */
  function setupReveal() {
    var items = Array.prototype.slice.call(document.querySelectorAll("[data-reveal]"));
    if (!items.length) return;

    // Stagger children of a group so cards appear one after another.
    document.querySelectorAll("[data-reveal-group]").forEach(function (group) {
      Array.prototype.forEach.call(group.children, function (child, i) {
        child.setAttribute("data-reveal", "");
        child.style.setProperty("--reveal-delay", i * 90 + "ms");
        items.push(child);
      });
    });

    items.forEach(function (el) { el.classList.add("reveal"); });

    if (reduceMotion || !("IntersectionObserver" in window)) {
      items.forEach(function (el) { el.classList.add("is-visible"); });
      return;
    }

    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.12, rootMargin: "0px 0px -40px 0px" });

    items.forEach(function (el) { observer.observe(el); });
  }

  /* ---------- Number counters ---------- */
  function formatNumber(value, decimals) {
    return value.toLocaleString("id-ID", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals
    });
  }

  function animateCount(el) {
    var target = parseFloat(String(el.getAttribute("data-count")).replace(",", "."));
    if (isNaN(target)) return;
    var decimals = parseInt(el.getAttribute("data-decimals") || "0", 10);

    if (reduceMotion) {
      el.textContent = formatNumber(target, decimals);
      return;
    }

    var duration = 1200;
    var start = null;
    function step(ts) {
      if (start === null) start = ts;
      var progress = Math.min((ts - start) / duration, 1);
      var eased = 1 - Math.pow(1 - progress, 3);
      el.textContent = formatNumber(target * eased, decimals);
      if (progress < 1) window.requestAnimationFrame(step);
    }
    window.requestAnimationFrame(step);
  }

  function setupCounters() {
    var counters = document.querySelectorAll("[data-count]");
    if (!counters.length) return;

    if (!("IntersectionObserver" in window)) {
      counters.forEach(animateCount);
      return;
    }

    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          animateCount(entry.target);
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.4 });

    counters.forEach(function (el) { observer.observe(el); });
  }

  /* ---------- Hero video play/pause ---------- */
  function setupHeroVideo() {
    var video = document.getElementById("hero-video");
    var toggle = document.getElementById("hero-video-toggle");
    if (!video || !toggle) return;

    if (reduceMotion) {
      video.pause();
      video.removeAttribute("autoplay");
    }

    function sync() {
      toggle.textContent = video.paused ? "Putar video" : "Jeda video";
      toggle.setAttribute("aria-pressed", video.paused ? "false" : "true");
    }

    toggle.addEventListener("click", function () {
      if (video.paused) { video.play(); } else { video.pause(); }
    });
    video.addEventListener("play", sync);
    video.addEventListener("pause", sync);
    sync();
  }

  /* ---------- Header shadow on scroll ---------- */
  function setupHeader() {
    var head = document.querySelector(".site-head");
    if (!head) return;
    function onScroll() {
      head.classList.toggle("is-scrolled", window.scrollY > 8);
    }
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  document.addEventListener("DOMContentLoaded", function () {
    setupReveal();
    setupCounters();
    setupHeroVideo();
    setupHeader();
  });
})();
