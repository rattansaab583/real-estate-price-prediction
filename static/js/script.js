(() => {
  const palette = ["#267568", "#bf7b39", "#6d8394", "#b65d40", "#78966b", "#c5aa4d", "#78647d"];
  document.querySelectorAll("canvas[data-chart]").forEach((canvas) => {
    if (typeof Chart === "undefined") return;
    let rows;
    try {
      rows = JSON.parse(canvas.dataset.values || "[]");
    } catch (error) {
      console.error("Could not load chart data.", error);
      return;
    }
    const isLocations = canvas.dataset.chart === "locations";
    new Chart(canvas, {
      type: isLocations ? "bar" : "doughnut",
      data: {
        labels: rows.map((row) => row.label),
        datasets: [{
          data: rows.map((row) => row.value),
          backgroundColor: isLocations
            ? rows.map((_, index) => palette[index % palette.length])
            : palette,
          borderColor: isLocations
            ? rows.map((_, index) => palette[index % palette.length])
            : "#ffffff",
          borderWidth: isLocations ? 0 : 3,
          borderRadius: isLocations ? 8 : 0,
          hoverOffset: isLocations ? 0 : 5,
          maxBarThickness: 38,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: isLocations ? undefined : "68%",
        plugins: {
          legend: {
            display: !isLocations,
            position: "bottom",
            labels: { usePointStyle: true, boxWidth: 7, padding: 18, color: "#65718a", font: { family: "DM Sans", size: 11 } },
          },
          tooltip: {
            callbacks: {
              label: (context) => isLocations
                ? ` ${new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR", maximumFractionDigits: 0 }).format(context.raw)}`
                : ` ${context.label}: ${context.raw} properties`,
            },
          },
        },
        scales: isLocations ? {
          x: { grid: { display: false }, ticks: { color: "#65718a", font: { family: "DM Sans", size: 11 } } },
          y: { beginAtZero: true, grid: { color: "#e8ede9" }, ticks: { color: "#77817d", callback: (value) => `₹${(value / 10000000).toFixed(1)}Cr` } },
        } : {},
      },
    });
  });

  const stateSelect = document.getElementById("State");
  const citySelect = document.getElementById("City");
  if (stateSelect && citySelect) {
    const cityGroups = Array.from(citySelect.querySelectorAll("optgroup[data-state]"));
    const updateCities = () => {
      cityGroups.forEach((group) => {
        group.hidden = group.dataset.state !== stateSelect.value;
      });
      const selectedOption = citySelect.options[citySelect.selectedIndex];
      if (selectedOption && selectedOption.parentElement.tagName === "OPTGROUP"
        && selectedOption.parentElement.dataset.state !== stateSelect.value) {
        citySelect.value = "";
      }
    };
    stateSelect.addEventListener("change", updateCities);
    updateCities();
  }

  const menuButton = document.getElementById("mobile-menu");
  const sidebar = document.getElementById("sidebar");
  if (menuButton && sidebar) {
    const syncMenuState = () => {
      const isOpen = sidebar.classList.contains("sidebar-open");
      menuButton.setAttribute("aria-expanded", String(isOpen));
      menuButton.setAttribute("aria-label", isOpen ? "Close navigation" : "Open navigation");
    };
    menuButton.addEventListener("click", () => {
      sidebar.classList.toggle("sidebar-open");
      syncMenuState();
    });
    document.addEventListener("click", (event) => {
      if (window.innerWidth <= 860 && sidebar.classList.contains("sidebar-open")
        && !sidebar.contains(event.target) && !menuButton.contains(event.target)) {
        sidebar.classList.remove("sidebar-open");
        syncMenuState();
      }
    });
  }
})();
