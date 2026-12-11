document.addEventListener("DOMContentLoaded", () => {
  // Mobile navigation toggle
  const navToggle = document.getElementById("navToggle");
  const navLinks = document.getElementById("navLinks");
  if (navToggle && navLinks) {
    navToggle.addEventListener("click", () => {
      const isOpen = navLinks.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(isOpen));
    });
  }

  // Sample dataset profile loader on Prediction page
  const form = document.getElementById("predictionForm");
  if (form) {
    const presetButtons = document.querySelectorAll("[data-preset]");
    presetButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const payload = btn.getAttribute("data-values");
        if (!payload) return;
        try {
          const values = JSON.parse(payload);
          Object.entries(values).forEach(([key, val]) => {
            const input = form.querySelector(`[name="${key}"]`);
            if (input) {
              input.value = val;
              const group = input.closest(".form-group");
              if (group) group.classList.remove("has-error");
            }
          });
        } catch (err) {
          console.error("Failed to parse preset sample values:", err);
        }
      });
    });

    const clearBtn = document.getElementById("clearFormBtn");
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        form.querySelectorAll("input[type='number']").forEach((input) => {
          input.value = "";
          const group = input.closest(".form-group");
          if (group) group.classList.remove("has-error");
        });
      });
    }

    // Light client-side numeric guard before form submission
    form.addEventListener("submit", (event) => {
      let hasError = false;
      const clientAlert = document.getElementById("clientValidationAlert");
      form.querySelectorAll("input[type='number']").forEach((input) => {
        const group = input.closest(".form-group");
        const val = input.value.trim();
        const num = Number(val);
        const min = Number(input.getAttribute("min"));
        const max = Number(input.getAttribute("max"));

        if (val === "" || Number.isNaN(num) || num < min || num > max) {
          hasError = true;
          if (group) group.classList.add("has-error");
        } else if (group) {
          group.classList.remove("has-error");
        }
      });

      if (hasError) {
        event.preventDefault();
        if (clientAlert) {
          clientAlert.hidden = false;
          clientAlert.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      } else if (clientAlert) {
        clientAlert.hidden = true;
      }
    });
  }
});
