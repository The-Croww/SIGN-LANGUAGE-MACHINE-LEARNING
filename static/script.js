// =============================================
// STATE VARIABLES
// =============================================
let currentWord = '';

// =============================================
// PREVIEW WORD
// =============================================
function previewWord() {
    const input = document.getElementById('word-input');
    const word = input.value.toUpperCase().trim().replace(/[^A-Z0-9 ]/g, '');
    currentWord = word;

    const previewRow = document.getElementById('preview-row');
    previewRow.innerHTML = '';

    if (!word) {
        previewRow.innerHTML = '<div style="color:#484F58;">Type a word and click Preview</div>';
        return;
    }

    // Create preview boxes for each letter
    for (let i = 0; i < word.length; i++) {
        const char = word[i];

        if (char === ' ') {
            // Space indicator
            const space = document.createElement('div');
            space.className = 'preview-space';
            previewRow.appendChild(space);
        } else {
            // Letter box
            const box = document.createElement('div');
            box.className = 'preview-box';
            box.textContent = char;
            previewRow.appendChild(box);
        }
    }

    // Letter count hint
    const hint = document.createElement('span');
    hint.style.cssText = 'margin-left:10px; color:#484F58; font-size:12px;';
    hint.textContent = `${word.replace(/ /g, '').length} letters`;
    previewRow.appendChild(hint);
}

// =============================================
// GENERATE ASL
// =============================================
async function generateASL() {
    const word = document.getElementById('word-input').value.toUpperCase().trim().replace(/[^A-Z0-9 ]/g, '');

    if (!word) {
        alert('Please type a word first!');
        return;
    }

    currentWord = word;

    const empty = document.getElementById('empty-state');
    const loading = document.getElementById('loading-state');
    const grid = document.getElementById('asl-grid');
    const wordBar = document.getElementById('word-bar');

    // Show loading state
    empty.style.display = 'none';
    grid.style.display = 'none';
    loading.style.display = 'block';
    wordBar.style.display = 'none';

    try {
        // Fetch ASL signs from server
        const response = await fetch('/get_sign_images', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ word: word })
        });

        const data = await response.json();

        // Hide loading, show grid
        loading.style.display = 'none';
        grid.style.display = 'flex';
        wordBar.style.display = 'flex';

        // Update spelled word display
        document.getElementById('spelled-word').textContent = data.word;
        grid.innerHTML = '';

        if (data.signs.length === 0) {
            grid.innerHTML = '<div class="empty-text">No signs found</div>';
            return;
        }

        // Create a card for each sign
        data.signs.forEach((sign, index) => {
            // Add arrow connector between cards
            if (index > 0) {
                const conn = document.createElement('div');
                conn.className = 'connector';
                conn.textContent = '→';
                grid.appendChild(conn);
            }

            // Create sign card
            const card = document.createElement('div');
            card.className = 'asl-card';

            // Confidence badge styling
            let confClass = 'asl-conf';
            let confText = 'From dataset';

            if (sign.confidence > 0) {
                confText = sign.confidence + '% match';
                if (sign.confidence < 70) {
                    confClass += ' low';
                }
            } else {
                confClass += ' none';
            }

            // Image source from Flask route
            const imgSrc = `/img/${sign.label}`;

            card.innerHTML = `
                <div class="asl-number">Sign #${index + 1}</div>
                <div class="asl-img-container">
                    <img src="${imgSrc}" alt="Sign for ${sign.label}"
                         onerror="this.style.display='none'; this.nextSibling.style.display='flex';" />
                    <div style="font-size:60px; color:#30363D; display:none;">${sign.char}</div>
                </div>
                <div class="asl-letter">${sign.char === ' ' ? '␣' : sign.char}</div>
                <div class="asl-ref">${sign.reference}</div>
                <div class="${confClass}">${confText}</div>
            `;

            grid.appendChild(card);
        });

        // Scroll to ASL grid
        setTimeout(() => {
            grid.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }, 300);

    } catch (err) {
        loading.style.display = 'none';
        empty.style.display = 'block';
        empty.querySelector('.empty-text').textContent = 'Error: ' + err;
    }
}

// =============================================
// UPLOAD IMAGE
// =============================================
document.getElementById('file-input').addEventListener('change', async function(e) {
    const file = e.target.files[0];
    if (!file) return;

    // Show image preview
    const reader = new FileReader();
    reader.onload = function(evt) {
        document.getElementById('result-img').src = evt.target.result;
        document.getElementById('result-preview').style.display = 'block';
    };
    reader.readAsDataURL(file);

    // Upload to server for prediction
    const formData = new FormData();
    formData.append('image', file);

    document.getElementById('pred-letter').textContent = '...';
    document.getElementById('conf-text').textContent = 'Analyzing...';

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.error) {
            document.getElementById('pred-letter').textContent = '❌';
            document.getElementById('conf-text').textContent = data.error;
        } else {
            document.getElementById('pred-letter').textContent = data.class_name;
            document.getElementById('conf-text').textContent = data.confidence + '%';
            document.getElementById('conf-text').style.color = data.confidence >= 90 ? '#3FB950' : '#D29922';
        }
    } catch (err) {
        document.getElementById('pred-letter').textContent = '❌';
        document.getElementById('conf-text').textContent = 'Failed';
    }
});

// Drag and drop for upload
const uploadBox = document.getElementById('upload-box');

uploadBox.addEventListener('dragover', function(e) {
    e.preventDefault();
    uploadBox.style.borderColor = '#58A6FF';
});

uploadBox.addEventListener('dragleave', function() {
    uploadBox.style.borderColor = '#30363D';
});

uploadBox.addEventListener('drop', function(e) {
    e.preventDefault();
    uploadBox.style.borderColor = '#30363D';

    const file = e.dataTransfer.files[0];
    if (file) {
        const dt = new DataTransfer();
        dt.items.add(file);
        document.getElementById('file-input').files = dt.files;
        document.getElementById('file-input').dispatchEvent(new Event('change'));
    }
});

// =============================================
// SPEAK WORD
// =============================================
function speakWord() {
    if (!currentWord) return;

    const utterance = new SpeechSynthesisUtterance(currentWord);
    utterance.rate = 0.7;
    speechSynthesis.speak(utterance);
}

// =============================================
// ENTER KEY SUPPORT
// =============================================
document.getElementById('word-input').addEventListener('keydown', function(e) {
    if (e.key === 'Enter') {
        e.preventDefault();
        previewWord();
        generateASL();
    }
});