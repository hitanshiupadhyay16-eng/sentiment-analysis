document.addEventListener('DOMContentLoaded', () => {
    // UI Elements
    const textInput = document.getElementById('text-input');
    const charCount = document.getElementById('char-count');
    const analyzeBtn = document.getElementById('analyze-btn');
    
    // Result Pane Elements
    const loadingOverlay = document.getElementById('loading-overlay');
    const resultContent = document.getElementById('result-content');
    const emptyState = document.getElementById('empty-state');
    
    // Sentiment Values
    const sentimentText = document.getElementById('sentiment-text');
    const sentimentEmoji = document.getElementById('sentiment-emoji');
    const confidenceVal = document.getElementById('confidence-val');
    const confidenceFill = document.getElementById('confidence-fill');
    const emotionVal = document.getElementById('emotion-val');
    const subjectivityVal = document.getElementById('subjectivity-val');
    const keywordsContainer = document.getElementById('keywords-container');

    // Chart Instances
    let pieChartInstance = null;
    let barChartInstance = null;

    // --- 1. Single Text Analysis ---
    
    textInput.addEventListener('input', () => {
        const len = textInput.value.length;
        charCount.textContent = `${len} character${len !== 1 ? 's' : ''}`;
    });

    analyzeBtn.addEventListener('click', async () => {
        const text = textInput.value.trim();
        if (!text) {
            showToast('Please enter some text to analyze.', 'error');
            return;
        }

        // Show loading
        emptyState.classList.add('hidden');
        resultContent.classList.add('hidden');
        loadingOverlay.classList.remove('hidden');

        try {
            const response = await fetch('/api/analyze', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text })
            });
            
            if (!response.ok) throw new Error('API Error');
            
            const data = await response.json();
            
            // Populate Results
            populateSingleResult(data);
            
            // Hide loading, show result
            loadingOverlay.classList.add('hidden');
            resultContent.classList.remove('hidden');
            
        } catch (error) {
            console.error(error);
            loadingOverlay.classList.add('hidden');
            emptyState.classList.remove('hidden');
            showToast('An error occurred during analysis.', 'error');
        }
    });

    function populateSingleResult(data) {
        sentimentText.textContent = data.sentiment;
        confidenceVal.textContent = `${data.confidence}%`;
        emotionVal.textContent = data.emotion;
        subjectivityVal.textContent = data.subjectivity;
        
        // Meter Logic
        confidenceFill.style.width = `${data.confidence}%`;
        confidenceFill.className = 'meter-fill'; // reset
        
        let emoji = '😐';
        if (data.sentiment === 'Positive') {
            emoji = '🤩';
            sentimentText.style.color = 'var(--success)';
            confidenceFill.classList.add('pos-bg');
        } else if (data.sentiment === 'Negative') {
            emoji = '😡';
            sentimentText.style.color = 'var(--danger)';
            confidenceFill.classList.add('neg-bg');
        } else {
            emoji = '😐';
            sentimentText.style.color = 'var(--neutral)';
            confidenceFill.classList.add('neu-bg');
        }
        sentimentEmoji.textContent = emoji;
        
        // Keywords
        keywordsContainer.innerHTML = '';
        if (data.keywords && data.keywords.length > 0) {
            data.keywords.forEach(kw => {
                const span = document.createElement('span');
                span.className = 'tag';
                span.textContent = kw;
                keywordsContainer.appendChild(span);
            });
        } else {
            keywordsContainer.innerHTML = '<span style="color: var(--text-muted); font-size: 0.9rem;">None found</span>';
        }
    }

    // --- 2. Dataset Upload Analysis ---
    
    const dropZone = document.getElementById('drop-zone');
    const fileUpload = document.getElementById('file-upload');
    const uploadLoading = document.getElementById('upload-loading');
    const dashboardResults = document.getElementById('dashboard-results');
    
    // Drag & Drop events
    dropZone.addEventListener('click', () => fileUpload.click());
    
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });
    
    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }
    
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'), false);
    });
    
    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'), false);
    });
    
    dropZone.addEventListener('drop', handleDrop, false);
    fileUpload.addEventListener('change', (e) => handleFiles(e.target.files));

    function handleDrop(e) {
        const dt = e.dataTransfer;
        const files = dt.files;
        handleFiles(files);
    }

    function handleFiles(files) {
        if (files.length === 0) return;
        const file = files[0];
        
        if (!file.name.endsWith('.csv')) {
            showToast('Please upload a valid CSV file.', 'error');
            return;
        }
        
        uploadDataset(file);
    }

    async function uploadDataset(file) {
        const formData = new FormData();
        formData.append('file', file);
        
        uploadLoading.classList.remove('hidden');
        dashboardResults.classList.add('hidden');
        
        try {
            const response = await fetch('/api/upload', {
                method: 'POST',
                body: formData
            });
            
            const data = await response.json();
            
            if (!response.ok) {
                throw new Error(data.error || 'Upload failed');
            }
            
            populateDashboard(data);
            
            uploadLoading.classList.add('hidden');
            dashboardResults.classList.remove('hidden');
            showToast('Dataset analyzed successfully!', 'success');
            
        } catch (error) {
            console.error(error);
            uploadLoading.classList.add('hidden');
            showToast(error.message, 'error');
        }
    }

    function populateDashboard(data) {
        // Update Stats
        document.getElementById('total-val').textContent = data.total;
        document.getElementById('total-pos').textContent = data.positive;
        document.getElementById('total-neg').textContent = data.negative;
        document.getElementById('total-neu').textContent = data.neutral;
        
        // Render Charts
        renderCharts(data.distribution);
    }

    function renderCharts(dist) {
        const labels = ['Positive', 'Negative', 'Neutral'];
        const values = [dist.Positive, dist.Negative, dist.Neutral];
        const bgColors = ['#22C55E', '#EF4444', '#94A3B8'];
        const borderColors = ['#16a34a', '#dc2626', '#64748b'];

        // Pie Chart
        const pieCtx = document.getElementById('pieChart').getContext('2d');
        if (pieChartInstance) pieChartInstance.destroy();
        pieChartInstance = new Chart(pieCtx, {
            type: 'doughnut',
            data: {
                labels: labels,
                datasets: [{
                    data: values,
                    backgroundColor: bgColors,
                    borderColor: 'rgba(15, 23, 42, 1)',
                    borderWidth: 2
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: 'bottom', labels: { color: '#F8FAFC' } }
                }
            }
        });

        // Bar Chart
        const barCtx = document.getElementById('barChart').getContext('2d');
        if (barChartInstance) barChartInstance.destroy();
        barChartInstance = new Chart(barCtx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Reviews Count',
                    data: values,
                    backgroundColor: bgColors,
                    borderColor: borderColors,
                    borderWidth: 1,
                    borderRadius: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: { beginAtZero: true, grid: { color: 'rgba(255,255,255,0.1)' }, ticks: { color: '#94A3B8' } },
                    x: { grid: { display: false }, ticks: { color: '#94A3B8' } }
                },
                plugins: {
                    legend: { display: false }
                }
            }
        });
    }

    // --- Toast Utility ---
    function showToast(message, type = 'success') {
        const toast = document.getElementById('toast');
        toast.innerHTML = `
            <i class="fa-solid fa-${type === 'success' ? 'check-circle' : 'circle-exclamation'} toast-icon ${type}"></i>
            <span>${message}</span>
        `;
        toast.classList.add('show');
        
        setTimeout(() => {
            toast.classList.remove('show');
        }, 3000);
    }
});
