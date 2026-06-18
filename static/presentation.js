/* signyarn! Presentation Controller */
(function () {
    const slides = document.querySelectorAll('.slide');
    const navItems = document.querySelectorAll('.snav-item');
    const curNum = document.getElementById('cur-num');
    const footerNum = document.getElementById('footer-slide-num');
    const prevBtn = document.getElementById('prev-btn');
    const nextBtn = document.getElementById('next-btn');

    let current = 0;
    const total = slides.length;

    function goTo(index) {
        if (index < 0 || index >= total) return;

        const dir = index > current ? 1 : -1;
        const prev = slides[current];

        prev.classList.remove('active');
        prev.classList.add(dir > 0 ? 'exit-left' : 'exit-right');
        setTimeout(() => prev.classList.remove('exit-left', 'exit-right'), 400);

        current = index;
        slides[current].classList.add('active');

        // Update counter
        curNum.textContent = current + 1;
        footerNum.textContent = String(current + 1).padStart(2, '0');

        // Update sidebar
        navItems.forEach(n => {
            n.classList.toggle('active', parseInt(n.dataset.slide) === current);
        });

        // Buttons
        prevBtn.disabled = current === 0;
        nextBtn.disabled = current === total - 1;
    }

    function changeSlide(dir) {
        goTo(current + dir);
    }

    // Sidebar clicks
    navItems.forEach(item => {
        item.addEventListener('click', () => goTo(parseInt(item.dataset.slide)));
    });

    // Keyboard
    document.addEventListener('keydown', e => {
        if (e.key === 'ArrowRight' || e.key === 'ArrowDown') changeSlide(1);
        if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') changeSlide(-1);
    });

    // Touch swipe
    let touchX = 0;
    document.addEventListener('touchstart', e => touchX = e.touches[0].clientX);
    document.addEventListener('touchend', e => {
        const dx = e.changedTouches[0].clientX - touchX;
        if (Math.abs(dx) > 50) changeSlide(dx < 0 ? 1 : -1);
    });

    // Init
    document.getElementById('total-num').textContent = total;
    prevBtn.disabled = true;
    window.changeSlide = changeSlide;

    goTo(0);
})();
