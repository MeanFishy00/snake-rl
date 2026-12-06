(() => {
  const canvas = document.getElementById('training-canvas');
  const context = canvas.getContext('2d');
  const chart = document.getElementById('score-chart');
  const chartContext = chart.getContext('2d');

  const elements = {
    score: document.getElementById('train-score'),
    best: document.getElementById('train-best'),
    episodes: document.getElementById('train-episodes'),
    epsilon: document.getElementById('train-epsilon'),
    overlay: document.getElementById('training-overlay'),
    overlayTitle: document.getElementById('training-overlay-title'),
    overlayText: document.getElementById('training-overlay-text'),
    overlayToggle: document.getElementById('toggle-training'),
    sidebarToggle: document.getElementById('sidebar-toggle'),
    restart: document.getElementById('restart-episode'),
    speedSlider: document.getElementById('speed-slider'),
    speedValue: document.getElementById('speed-value'),
    connection: document.getElementById('connection-status'),
    lastEvent: document.getElementById('last-event'),
    metricSteps: document.getElementById('metric-steps'),
    metricAverage: document.getElementById('metric-average'),
    metricReward: document.getElementById('metric-reward'),
    metricMemory: document.getElementById('metric-memory'),
    metricLoss: document.getElementById('metric-loss'),
    metricDevice: document.getElementById('metric-device'),
  };

  const directionVectors = [
    { x: 0, y: -1 },
    { x: 1, y: 0 },
    { x: 0, y: 1 },
    { x: -1, y: 0 },
  ];

  let socket = null;
  let connected = false;
  let latestState = null;
  let boardPixels = 600;
  let chartWidth = 300;
  let chartHeight = 160;
  let reconnectTimer = null;
  let lastEventText = 'Waiting for training data';
  let speedSendTimer = null;

  function sendCommand(command) {
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify(command));
    }
  }

  function connect() {
    const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws';
    socket = new WebSocket(`${protocol}://${window.location.host}/ws`);

    socket.addEventListener('open', () => {
      connected = true;
      elements.connection.textContent = 'Connected to trainer';
      updateInterface();
    });

    socket.addEventListener('message', (message) => {
      latestState = JSON.parse(message.data);

      if (latestState.event) {
        lastEventText = formatEvent(latestState.event);
      }

      updateInterface();
    });

    socket.addEventListener('close', () => {
      connected = false;
      elements.connection.textContent = 'Disconnected — retrying';
      updateInterface();

      if (!reconnectTimer) {
        reconnectTimer = window.setTimeout(() => {
          reconnectTimer = null;
          connect();
        }, 1000);
      }
    });
  }

  function formatEvent(event) {
    const labels = {
      food: 'Ate an apple',
      wall: 'Episode ended: hit a wall',
      self: 'Episode ended: hit itself',
      timeout: 'Episode ended: no food found in time',
      win: 'Episode ended: board completed',
      restarted: 'Episode restarted',
    };
    return labels[event] || event;
  }

  function formatInteger(value) {
    return Number(value || 0).toLocaleString();
  }

  function updateInterface() {
    const running = Boolean(latestState && latestState.running);
    const controlsEnabled = connected && Boolean(latestState);

    elements.overlayToggle.disabled = !controlsEnabled;
    elements.sidebarToggle.disabled = !controlsEnabled;
    elements.restart.disabled = !controlsEnabled;

    const toggleText = running ? 'Pause training' : 'Start training';
    elements.overlayToggle.textContent = toggleText;
    elements.sidebarToggle.textContent = running ? 'Pause' : 'Start';

    if (!latestState) {
      elements.overlay.classList.add('visible');
      elements.overlayTitle.textContent = connected ? 'Waiting' : 'Connecting';
      elements.overlayText.textContent = connected
        ? 'Waiting for the first training update.'
        : 'Connecting to the Python training server.';
      elements.lastEvent.textContent = lastEventText;
      return;
    }

    elements.score.textContent = formatInteger(latestState.score);
    elements.best.textContent = formatInteger(latestState.best_score);
    elements.episodes.textContent = formatInteger(latestState.completed_episodes);
    elements.epsilon.textContent = `${Math.round(latestState.epsilon * 100)}%`;
    elements.metricSteps.textContent = formatInteger(latestState.total_steps);
    elements.metricAverage.textContent = latestState.average_score.toFixed(2);
    elements.metricReward.textContent = latestState.episode_reward.toFixed(2);
    elements.metricMemory.textContent = formatInteger(latestState.memory_size);
    elements.metricLoss.textContent = latestState.average_loss > 0
      ? latestState.average_loss.toFixed(4)
      : '—';
    elements.metricDevice.textContent = latestState.device;
    elements.lastEvent.textContent = lastEventText;

    if (document.activeElement !== elements.speedSlider) {
      elements.speedSlider.value = latestState.speed;
    }
    elements.speedValue.textContent = latestState.speed;

    if (!connected) {
      elements.overlay.classList.add('visible');
      elements.overlayTitle.textContent = 'Disconnected';
      elements.overlayText.textContent = 'Trying to reconnect to the training server.';
    } else if (!running) {
      elements.overlay.classList.add('visible');
      elements.overlayTitle.textContent = 'Training paused';
      elements.overlayText.textContent = 'Start training to watch the agent learn.';
    } else {
      elements.overlay.classList.remove('visible');
    }
  }

  function resizeBoard() {
    const size = canvas.parentElement.clientWidth;
    const pixelRatio = window.devicePixelRatio || 1;
    boardPixels = size;
    canvas.width = Math.floor(size * pixelRatio);
    canvas.height = Math.floor(size * pixelRatio);
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  }

  function resizeChart() {
    const pixelRatio = window.devicePixelRatio || 1;
    chartWidth = chart.clientWidth;
    chartHeight = chart.clientHeight;
    chart.width = Math.floor(chartWidth * pixelRatio);
    chart.height = Math.floor(chartHeight * pixelRatio);
    chartContext.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  }

  function drawRoundedRect(x, y, width, height, radius) {
    context.beginPath();
    context.moveTo(x + radius, y);
    context.arcTo(x + width, y, x + width, y + height, radius);
    context.arcTo(x + width, y + height, x, y + height, radius);
    context.arcTo(x, y + height, x, y, radius);
    context.arcTo(x, y, x + width, y, radius);
    context.closePath();
  }

  function drawBoard(gridSize, cellSize) {
    const gradient = context.createLinearGradient(0, 0, boardPixels, boardPixels);
    gradient.addColorStop(0, '#081711');
    gradient.addColorStop(1, '#0d2118');
    context.fillStyle = gradient;
    context.fillRect(0, 0, boardPixels, boardPixels);

    context.strokeStyle = 'rgba(137, 220, 180, 0.055)';
    context.lineWidth = 1;

    for (let position = cellSize; position < boardPixels; position += cellSize) {
      context.beginPath();
      context.moveTo(position, 0);
      context.lineTo(position, boardPixels);
      context.stroke();
      context.beginPath();
      context.moveTo(0, position);
      context.lineTo(boardPixels, position);
      context.stroke();
    }
  }

  function drawFood(food, cellSize) {
    if (!food) return;

    const centerX = food.x * cellSize + cellSize / 2;
    const centerY = food.y * cellSize + cellSize / 2;
    const radius = cellSize * 0.32;
    const glow = context.createRadialGradient(centerX, centerY, radius * 0.1, centerX, centerY, radius * 1.8);
    glow.addColorStop(0, 'rgba(255, 93, 115, 0.62)');
    glow.addColorStop(1, 'rgba(255, 93, 115, 0)');

    context.fillStyle = glow;
    context.beginPath();
    context.arc(centerX, centerY, radius * 1.8, 0, Math.PI * 2);
    context.fill();

    context.fillStyle = '#ff5d73';
    context.beginPath();
    context.arc(centerX, centerY, radius, 0, Math.PI * 2);
    context.fill();
  }

  function drawSnake(snake, directionIndex, cellSize) {
    const direction = directionVectors[directionIndex] || directionVectors[1];

    snake.forEach((segment, index) => {
      const inset = index === 0 ? cellSize * 0.08 : cellSize * 0.12;
      const x = segment.x * cellSize + inset;
      const y = segment.y * cellSize + inset;
      const size = cellSize - inset * 2;
      const brightness = Math.max(0.55, 1 - index / Math.max(snake.length * 1.25, 1));

      context.fillStyle = index === 0 ? '#8cf7ad' : `rgba(88, 227, 137, ${brightness})`;
      drawRoundedRect(x, y, size, size, cellSize * 0.24);
      context.fill();

      if (index === 0) {
        const eyeOffset = cellSize * 0.16;
        const eyeRadius = cellSize * 0.055;
        const centerX = segment.x * cellSize + cellSize / 2;
        const centerY = segment.y * cellSize + cellSize / 2;
        const perpendicular = { x: -direction.y, y: direction.x };
        const forward = cellSize * 0.13;

        context.fillStyle = '#062017';
        [-1, 1].forEach((side) => {
          context.beginPath();
          context.arc(
            centerX + direction.x * forward + perpendicular.x * eyeOffset * side,
            centerY + direction.y * forward + perpendicular.y * eyeOffset * side,
            eyeRadius,
            0,
            Math.PI * 2
          );
          context.fill();
        });
      }
    });
  }

  function drawChart() {
    chartContext.clearRect(0, 0, chartWidth, chartHeight);
    chartContext.fillStyle = 'rgba(255, 255, 255, 0.035)';
    chartContext.fillRect(0, 0, chartWidth, chartHeight);

    const scores = latestState ? latestState.recent_scores : [];

    if (!scores || scores.length < 2) {
      chartContext.fillStyle = '#9fb8ac';
      chartContext.font = '13px system-ui, sans-serif';
      chartContext.textAlign = 'center';
      chartContext.fillText('Complete episodes to build the learning curve', chartWidth / 2, chartHeight / 2);
      return;
    }

    const padding = 16;
    const width = chartWidth - padding * 2;
    const height = chartHeight - padding * 2;
    const maxScore = Math.max(5, ...scores);
    const stepX = width / Math.max(scores.length - 1, 1);

    chartContext.strokeStyle = 'rgba(137, 220, 180, 0.18)';
    chartContext.lineWidth = 1;
    chartContext.beginPath();
    chartContext.moveTo(padding, chartHeight - padding);
    chartContext.lineTo(chartWidth - padding, chartHeight - padding);
    chartContext.stroke();

    chartContext.strokeStyle = '#58e389';
    chartContext.lineWidth = 2;
    chartContext.beginPath();
    scores.forEach((score, index) => {
      const x = padding + index * stepX;
      const y = padding + height - (score / maxScore) * height;
      if (index === 0) {
        chartContext.moveTo(x, y);
      } else {
        chartContext.lineTo(x, y);
      }
    });
    chartContext.stroke();

    chartContext.fillStyle = '#9fb8ac';
    chartContext.font = '11px system-ui, sans-serif';
    chartContext.textAlign = 'right';
    chartContext.fillText(String(maxScore), chartWidth - 4, padding + 4);
    chartContext.textAlign = 'left';
    chartContext.fillText('0', 4, chartHeight - padding + 4);
  }

  function render() {
    const gridSize = latestState ? latestState.grid_size : 24;
    const cellSize = boardPixels / gridSize;
    context.clearRect(0, 0, boardPixels, boardPixels);
    drawBoard(gridSize, cellSize);

    if (latestState) {
      drawFood(latestState.food, cellSize);
      drawSnake(latestState.snake, latestState.direction, cellSize);
    }

    drawChart();
    window.requestAnimationFrame(render);
  }

  elements.overlayToggle.addEventListener('click', () => {
    sendCommand({ type: 'toggle' });
  });

  elements.sidebarToggle.addEventListener('click', () => {
    sendCommand({ type: 'toggle' });
  });

  elements.restart.addEventListener('click', () => {
    sendCommand({ type: 'reset_episode' });
  });

  elements.speedSlider.addEventListener('input', () => {
    elements.speedValue.textContent = elements.speedSlider.value;
    window.clearTimeout(speedSendTimer);
    speedSendTimer = window.setTimeout(() => {
      sendCommand({ type: 'speed', value: Number(elements.speedSlider.value) });
    }, 60);
  });

  window.addEventListener('resize', () => {
    resizeBoard();
    resizeChart();
  });

  resizeBoard();
  resizeChart();
  connect();
  window.requestAnimationFrame(render);
})();
