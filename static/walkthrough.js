/* signyarn! Walkthrough Animation Controller */
(function () {
    const scenes = document.querySelectorAll('.wt-scene');
    const progressFill = document.getElementById('progress-fill');
    const dotsContainer = document.getElementById('wt-dots');
    const prevBtn = document.getElementById('wt-prev');
    const nextBtn = document.getElementById('wt-next');

    let current = 0;
    const total = scenes.length;

    // Build dots
    for (let i = 0; i < total; i++) {
        const d = document.createElement('div');
        d.className = 'wt-dot' + (i === 0 ? ' active' : '');
        d.addEventListener('click', () => goTo(i));
        dotsContainer.appendChild(d);
    }

    function getDots() { return dotsContainer.querySelectorAll('.wt-dot'); }

    function goTo(index) {
        if (index < 0 || index >= total) return;

        scenes[current].classList.remove('active');
        current = index;
        scenes[current].classList.add('active');

        // Progress
        progressFill.style.width = ((current / (total - 1)) * 100) + '%';

        // Dots
        getDots().forEach((d, i) => d.classList.toggle('active', i === current));

        // Buttons
        prevBtn.disabled = current === 0;
        nextBtn.disabled = current === total - 1;
    }

    function wtPrev() { goTo(current - 1); }
    function wtNext() { goTo(current + 1); }

    // Keyboard
    document.addEventListener('keydown', e => {
        if (e.key === 'ArrowRight' || e.key === 'ArrowDown') wtNext();
        if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') wtPrev();
    });

    // Touch swipe
    let touchX = 0;
    document.addEventListener('touchstart', e => touchX = e.touches[0].clientX);
    document.addEventListener('touchend', e => {
        const dx = e.changedTouches[0].clientX - touchX;
        if (Math.abs(dx) > 50) { dx < 0 ? wtNext() : wtPrev(); }
    });

    // Background canvas — animated particle grid
    const canvas = document.getElementById('bg-canvas');
    const ctx = canvas.getContext('2d');

    function resize() {
        canvas.width = window.innerWidth;
        canvas.height = window.innerHeight;
    }
    resize();
    window.addEventListener('resize', resize);

    const DOTS = [];
    for (let i = 0; i < 80; i++) {
        DOTS.push({
            x: Math.random() * window.innerWidth,
            y: Math.random() * window.innerHeight,
            r: Math.random() * 1.5 + 0.5,
            vx: (Math.random() - 0.5) * 0.25,
            vy: (Math.random() - 0.5) * 0.25,
            alpha: Math.random() * 0.4 + 0.1
        });
    }

    function drawBg(ts) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        // Draw subtle grid lines
        ctx.strokeStyle = 'rgba(122,162,247,0.04)';
        ctx.lineWidth = 1;
        const gx = 60, gy = 60;
        for (let x = 0; x < canvas.width; x += gx) {
            ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, canvas.height); ctx.stroke();
        }
        for (let y = 0; y < canvas.height; y += gy) {
            ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); ctx.stroke();
        }

        // Move and draw dots
        DOTS.forEach(d => {
            d.x += d.vx;
            d.y += d.vy;
            if (d.x < 0) d.x = canvas.width;
            if (d.x > canvas.width) d.x = 0;
            if (d.y < 0) d.y = canvas.height;
            if (d.y > canvas.height) d.y = 0;

            ctx.beginPath();
            ctx.arc(d.x, d.y, d.r, 0, Math.PI * 2);
            ctx.fillStyle = `rgba(122,162,247,${d.alpha})`;
            ctx.fill();
        });

        // Connect nearby dots with lines
        for (let i = 0; i < DOTS.length; i++) {
            for (let j = i + 1; j < DOTS.length; j++) {
                const dx = DOTS[i].x - DOTS[j].x;
                const dy = DOTS[i].y - DOTS[j].y;
                const dist = Math.sqrt(dx * dx + dy * dy);
                if (dist < 100) {
                    ctx.strokeStyle = `rgba(122,162,247,${0.08 * (1 - dist / 100)})`;
                    ctx.lineWidth = 0.5;
                    ctx.beginPath();
                    ctx.moveTo(DOTS[i].x, DOTS[i].y);
                    ctx.lineTo(DOTS[j].x, DOTS[j].y);
                    ctx.stroke();
                }
            }
        }

        requestAnimationFrame(drawBg);
    }
    requestAnimationFrame(drawBg);

    // Init
    prevBtn.disabled = true;
    window.wtPrev = wtPrev;
    window.wtNext = wtNext;
    goTo(0);
})();
