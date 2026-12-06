(() => {
  const canvas = document.getElementById('game-canvas');
  const ctx = canvas.getContext('2d');
  const scoreElement = document.getElementById('score');
  const bestScoreElement = document.getElementById('best-score');
  const overlay = document.getElementById('overlay');
  const overlayTitle = document.getElementById('overlay-title');
  const overlayText = document.getElementById('overlay-text');
  const startButton = document.getElementById('start-button');

  const gridSize = 24;
  const startingTickRate = 135;
  const minimumTickRate = 68;
  const directions = {
    up: { x: 0, y: -1 },
    down: { x: 0, y: 1 },
    left: { x: -1, y: 0 },
    right: { x: 1, y: 0 },
  };
  const keyDirections = {
    arrowup: directions.up,
    w: directions.up,
    arrowdown: directions.down,
    s: directions.down,
    arrowleft: directions.left,
    a: directions.left,
    arrowright: directions.right,
    d: directions.right,
  };

  let boardPixels = 600;
  let snake = [];
  let direction = directions.right;
  let directionQueue = [];
  let food = null;
  let score = 0;
  let bestScore = Number(localStorage.getItem('snake-best-score')) || 0;
  let state = 'ready';
  let tickRate = startingTickRate;
  let accumulator = 0;
  let lastFrameTime = performance.now();
  let touchStart = null;

  bestScoreElement.textContent = bestScore;

  function resetGame() {
    const middle = Math.floor(gridSize / 2);
    snake = [
      { x: middle, y: middle },
      { x: middle - 1, y: middle },
      { x: middle - 2, y: middle },
    ];
    direction = directions.right;
    directionQueue = [];
    score = 0;
    tickRate = startingTickRate;
    accumulator = 0;
    scoreElement.textContent = score;
    placeFood();
  }

  function placeFood() {
    const emptyCells = [];

    for (let y = 0; y < gridSize; y += 1) {
      for (let x = 0; x < gridSize; x += 1) {
        if (!snake.some((segment) => segment.x === x && segment.y === y)) {
          emptyCells.push({ x, y });
        }
      }
    }

    food = emptyCells[Math.floor(Math.random() * emptyCells.length)];
  }

  function startGame() {
    resetGame();
    state = 'running';
    hideOverlay();
  }

  function pauseGame() {
    state = 'paused';
    showOverlay('Paused', 'Take a breath. Press Space when you are ready.', 'Resume');
  }

  function resumeGame() {
    state = 'running';
    hideOverlay();
  }

  function endGame(didWin = false) {
    state = 'gameover';

    if (score > bestScore) {
      bestScore = score;
      localStorage.setItem('snake-best-score', String(bestScore));
      bestScoreElement.textContent = bestScore;
    }

    showOverlay(
      didWin ? 'You win!' : 'Game over',
      didWin ? 'You filled the whole board. Incredible!' : `Final score: ${score}. Try to beat your best!`,
      'Play again'
    );
  }

  function handlePrimaryAction() {
    if (state === 'running') {
      pauseGame();
    } else if (state === 'paused') {
      resumeGame();
    } else {
      startGame();
    }
  }

  function showOverlay(title, text, buttonText) {
    overlayTitle.textContent = title;
    overlayText.textContent = text;
    startButton.textContent = buttonText;
    overlay.classList.add('visible');
  }

  function hideOverlay() {
    overlay.classList.remove('visible');
  }

  function queueDirection(nextDirection) {
    const lastDirection = directionQueue[directionQueue.length - 1] || direction;
    const isOpposite = nextDirection.x === -lastDirection.x && nextDirection.y === -lastDirection.y;
    const isSame = nextDirection.x === lastDirection.x && nextDirection.y === lastDirection.y;

    if (!isOpposite && !isSame && directionQueue.length < 3) {
      directionQueue.push(nextDirection);
    }
  }

  function update() {
    if (directionQueue.length > 0) {
      direction = directionQueue.shift();
    }

    const head = snake[0];
    const nextHead = { x: head.x + direction.x, y: head.y + direction.y };
    const hitWall = nextHead.x < 0 || nextHead.x >= gridSize || nextHead.y < 0 || nextHead.y >= gridSize;
    const willEat = food && nextHead.x === food.x && nextHead.y === food.y;
    const bodyToCheck = willEat ? snake : snake.slice(0, -1);
    const hitSelf = bodyToCheck.some((segment) => segment.x === nextHead.x && segment.y === nextHead.y);

    if (hitWall || hitSelf) {
      endGame();
      return;
    }

    snake.unshift(nextHead);

    if (willEat) {
      score += 10;
      scoreElement.textContent = score;
      tickRate = Math.max(minimumTickRate, tickRate - 3);

      if (snake.length === gridSize * gridSize) {
        endGame(true);
        return;
      }

      placeFood();
    } else {
      snake.pop();
    }
  }

  function drawRoundedRect(x, y, width, height, radius) {
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + width, y, x + width, y + height, radius);
    ctx.arcTo(x + width, y + height, x, y + height, radius);
    ctx.arcTo(x, y + height, x, y, radius);
    ctx.arcTo(x, y, x + width, y, radius);
    ctx.closePath();
  }

  function drawBoard(cellSize) {
    const gradient = ctx.createLinearGradient(0, 0, boardPixels, boardPixels);
    gradient.addColorStop(0, '#081711');
    gradient.addColorStop(1, '#0d2118');
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, boardPixels, boardPixels);

    ctx.strokeStyle = 'rgba(137, 220, 180, 0.055)';
    ctx.lineWidth = 1;

    for (let position = cellSize; position < boardPixels; position += cellSize) {
      ctx.beginPath();
      ctx.moveTo(position, 0);
      ctx.lineTo(position, boardPixels);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, position);
      ctx.lineTo(boardPixels, position);
      ctx.stroke();
    }
  }

  function drawFood(cellSize) {
    if (!food) return;

    const centerX = food.x * cellSize + cellSize / 2;
    const centerY = food.y * cellSize + cellSize / 2;
    const radius = cellSize * 0.32;
    const glow = ctx.createRadialGradient(centerX, centerY, radius * 0.1, centerX, centerY, radius * 1.8);
    glow.addColorStop(0, 'rgba(255, 93, 115, 0.62)');
    glow.addColorStop(1, 'rgba(255, 93, 115, 0)');

    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(centerX, centerY, radius * 1.8, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#ff5d73';
    ctx.beginPath();
    ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#ffd0d7';
    ctx.beginPath();
    ctx.arc(centerX - radius * 0.28, centerY - radius * 0.3, radius * 0.22, 0, Math.PI * 2);
    ctx.fill();
  }

  function drawSnake(cellSize) {
    snake.forEach((segment, index) => {
      const inset = index === 0 ? cellSize * 0.08 : cellSize * 0.12;
      const x = segment.x * cellSize + inset;
      const y = segment.y * cellSize + inset;
      const size = cellSize - inset * 2;
      const brightness = Math.max(0.55, 1 - index / Math.max(snake.length * 1.25, 1));

      ctx.fillStyle = index === 0 ? '#8cf7ad' : `rgba(88, 227, 137, ${brightness})`;
      drawRoundedRect(x, y, size, size, cellSize * 0.24);
      ctx.fill();

      if (index === 0) {
        const eyeOffset = cellSize * 0.16;
        const eyeRadius = cellSize * 0.055;
        const centerX = segment.x * cellSize + cellSize / 2;
        const centerY = segment.y * cellSize + cellSize / 2;
        const perpendicular = { x: -direction.y, y: direction.x };
        const forward = cellSize * 0.13;

        ctx.fillStyle = '#062017';
        [-1, 1].forEach((side) => {
          ctx.beginPath();
          ctx.arc(
            centerX + direction.x * forward + perpendicular.x * eyeOffset * side,
            centerY + direction.y * forward + perpendicular.y * eyeOffset * side,
            eyeRadius,
            0,
            Math.PI * 2
          );
          ctx.fill();
        });
      }
    });
  }

  function draw() {
    if (!snake.length) return;

    const cellSize = boardPixels / gridSize;
    ctx.clearRect(0, 0, boardPixels, boardPixels);
    drawBoard(cellSize);
    drawFood(cellSize);
    drawSnake(cellSize);
  }

  function resizeCanvas() {
    const size = canvas.parentElement.clientWidth;
    const pixelRatio = window.devicePixelRatio || 1;
    boardPixels = size;
    canvas.width = Math.floor(size * pixelRatio);
    canvas.height = Math.floor(size * pixelRatio);
    ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    draw();
  }

  function gameLoop(frameTime) {
    const elapsed = frameTime - lastFrameTime;
    lastFrameTime = frameTime;

    if (state === 'running') {
      accumulator += elapsed;

      while (state === 'running' && accumulator >= tickRate) {
        update();
        accumulator -= tickRate;
      }
    }

    draw();
    requestAnimationFrame(gameLoop);
  }

  function handleDirectionInput(nextDirection) {
    if (state === 'ready' || state === 'gameover') {
      startGame();
    } else if (state === 'paused') {
      resumeGame();
    }

    queueDirection(nextDirection);
  }

  document.addEventListener('keydown', (event) => {
    const key = event.key.toLowerCase();

    if (key === ' ') {
      event.preventDefault();
      handlePrimaryAction();
      return;
    }

    const nextDirection = keyDirections[key];
    if (!nextDirection) return;

    event.preventDefault();
    handleDirectionInput(nextDirection);
  });

  startButton.addEventListener('click', handlePrimaryAction);

  document.querySelectorAll('[data-direction]').forEach((button) => {
    button.addEventListener('click', () => {
      handleDirectionInput(directions[button.dataset.direction]);
    });
  });

  canvas.addEventListener('touchstart', (event) => {
    const touch = event.changedTouches[0];
    touchStart = { x: touch.clientX, y: touch.clientY };
  }, { passive: true });

  canvas.addEventListener('touchmove', (event) => {
    event.preventDefault();
  }, { passive: false });

  canvas.addEventListener('touchend', (event) => {
    if (!touchStart) return;

    const touch = event.changedTouches[0];
    const deltaX = touch.clientX - touchStart.x;
    const deltaY = touch.clientY - touchStart.y;
    touchStart = null;

    if (Math.max(Math.abs(deltaX), Math.abs(deltaY)) < 24) return;

    if (Math.abs(deltaX) > Math.abs(deltaY)) {
      handleDirectionInput(deltaX > 0 ? directions.right : directions.left);
    } else {
      handleDirectionInput(deltaY > 0 ? directions.down : directions.up);
    }
  });

  window.addEventListener('resize', resizeCanvas);

  resetGame();
  resizeCanvas();
  requestAnimationFrame(gameLoop);
})();
