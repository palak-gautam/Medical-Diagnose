
/**
 * MEDICAL DIAGNOSE — FRONTEND CONTROLLER
 *
 * Handles:
 * 1. Symptom chip selection
 * 2. Symptom textarea synchronization
 * 3. Image upload and preview
 * 4. Drag-and-drop functionality
 * 5. File validation
 * 6. Loading overlay and pipeline animation
 * 7. Results bar animations
 * 8. Textarea auto-resizing
 */

document.addEventListener("DOMContentLoaded", () => {
  "use strict";

  // =========================================================
  // 01. ELEMENT REFERENCES
  // =========================================================

  const textarea = document.getElementById("symptoms");
  const chipsGrid = document.getElementById("chipsGrid");

  const dropZone = document.getElementById("dropZone");
  const imageInput = document.getElementById("imageInput");

  const dropIdle = document.getElementById("dropIdle");
  const dropPreview = document.getElementById("dropPreview");
  const previewImg = document.getElementById("previewImg");
  const previewName = document.getElementById("previewName");
  const removeBtn = document.getElementById("removeBtn");

  const form = document.getElementById("diagnoseForm");
  const submitBtn = document.getElementById("submitBtn");
  const loadingOverlay = document.getElementById("loadingOverlay");

  const MAX_FILE_SIZE = 16 * 1024 * 1024;

  const ALLOWED_MIME_TYPES = [
    "image/jpeg",
    "image/png",
    "image/bmp",
    "image/webp"
  ];

  const ALLOWED_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
  ];

  // =========================================================
  // 02. UTILITY FUNCTIONS
  // =========================================================

  function escapeRegex(value) {
    return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) {
      return bytes + " B";
    }

    if (bytes < 1024 * 1024) {
      return (bytes / 1024).toFixed(1) + " KB";
    }

    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  }

  function getFileExtension(filename) {
    const index = filename.lastIndexOf(".");

    return index >= 0
      ? filename.substring(index).toLowerCase()
      : "";
  }

  function isAllowedFile(file) {
    const extension = getFileExtension(file.name);

    const validMime = ALLOWED_MIME_TYPES.includes(file.type);
    const validExtension = ALLOWED_EXTENSIONS.includes(extension);

    // Some mobile browsers may provide an empty MIME type.
    return validExtension && (
      validMime || file.type === ""
    );
  }

  // =========================================================
  // 03. FILE ERROR DISPLAY
  // =========================================================

  function showFileError(message) {
    document.querySelectorAll(".file-error").forEach((item) => {
      item.remove();
    });

    const error = document.createElement("div");

    error.className = "alert-error file-error";
    error.style.marginTop = "10px";

    const icon = document.createElement("span");
    icon.textContent = "⚠";

    const text = document.createElement("span");
    text.textContent = message;

    error.append(icon, text);

    if (dropZone) {
      dropZone.after(error);
    }
  }

  function clearFileError() {
    document.querySelectorAll(".file-error").forEach((item) => {
      item.remove();
    });
  }

  // =========================================================
  // 04. SYMPTOM CHIP MANAGEMENT
  // =========================================================

  function addSymptomToTextarea(symptom) {
    if (!textarea || !symptom) {
      return;
    }

    const normalized = symptom.trim().toLowerCase();
    const current = textarea.value.trim();

    if (!current) {
      textarea.value = normalized;
      return;
    }

    // Avoid adding an already-entered symptom.
    const pattern = new RegExp(
      "(^|[,;\\n])\\s*" +
      escapeRegex(normalized) +
      "\\s*(?=$|[,;\\n])",
      "i"
    );

    if (pattern.test(current)) {
      return;
    }

    const separator = /[,;.\n]$/.test(current)
      ? " "
      : ", ";

    textarea.value = current + separator + normalized;
  }

  function removeSymptomFromTextarea(symptom) {
    if (!textarea || !symptom) {
      return;
    }

    const pattern = new RegExp(
      "\\b" + escapeRegex(symptom) + "\\b",
      "gi"
    );

    textarea.value = textarea.value
      .replace(pattern, "")
      .replace(/\s*[,;]\s*[,;]\s*/g, ", ")
      .replace(/^[\s,;]+/, "")
      .replace(/[\s,;]+$/, "")
      .replace(/\s{2,}/g, " ")
      .trim();
  }

  function synchronizeChips() {
    if (!textarea || !chipsGrid) {
      return;
    }

    const value = textarea.value.toLowerCase();

    chipsGrid.querySelectorAll(".chip").forEach((chip) => {
      const symptom = (chip.dataset.symptom || "").toLowerCase();

      if (!symptom) {
        return;
      }

      const pattern = new RegExp(
        "\\b" + escapeRegex(symptom) + "\\b",
        "i"
      );

      chip.classList.toggle("active", pattern.test(value));
    });
  }

  if (chipsGrid && textarea) {
    chipsGrid.addEventListener("click", (event) => {
      const chip = event.target.closest(".chip");

      if (!chip || !chipsGrid.contains(chip)) {
        return;
      }

      const symptom = chip.dataset.symptom;

      if (!symptom) {
        return;
      }

      const wasActive = chip.classList.contains("active");

      if (wasActive) {
        chip.classList.remove("active");
        removeSymptomFromTextarea(symptom.toLowerCase());
      } else {
        chip.classList.add("active");
        addSymptomToTextarea(symptom);
      }

      textarea.dispatchEvent(
        new Event("input", { bubbles: true })
      );
    });

    textarea.addEventListener("input", synchronizeChips);
  }

  // =========================================================
  // 05. TEXTAREA AUTO-RESIZE
  // =========================================================

  function resizeTextarea() {
    if (!textarea) {
      return;
    }

    textarea.style.height = "auto";

    textarea.style.height =
      Math.min(textarea.scrollHeight, 300) + "px";
  }

  if (textarea) {
    textarea.addEventListener("input", resizeTextarea);

    resizeTextarea();
    synchronizeChips();
  }

  // =========================================================
  // 06. IMAGE PREVIEW
  // =========================================================

  let currentPreviewUrl = null;

  function releasePreviewUrl() {
    if (currentPreviewUrl) {
      URL.revokeObjectURL(currentPreviewUrl);
      currentPreviewUrl = null;
    }
  }

  function clearImage() {
    if (imageInput) {
      imageInput.value = "";
    }

    releasePreviewUrl();

    if (previewImg) {
      previewImg.removeAttribute("src");
    }

    if (previewName) {
      previewName.textContent = "";
    }

    if (dropIdle) {
      dropIdle.style.display = "";
    }

    if (dropPreview) {
      dropPreview.style.display = "none";
    }

    if (dropZone) {
      dropZone.classList.remove("drag-over");
      dropZone.style.borderStyle = "dashed";
      dropZone.style.borderColor = "";
    }

    clearFileError();
  }

  function handleFile(file) {
    if (!file || !imageInput || !dropZone) {
      return;
    }

    clearFileError();

    if (!isAllowedFile(file)) {
      imageInput.value = "";
      showFileError(
        "Unsupported file type. Please use JPG, JPEG, PNG, BMP, or WEBP."
      );
      return;
    }

    if (file.size === 0) {
      imageInput.value = "";
      showFileError("The selected file is empty.");
      return;
    }

    if (file.size > MAX_FILE_SIZE) {
      imageInput.value = "";
      showFileError("File too large. Maximum allowed size is 16 MB.");
      return;
    }

    // Assign the selected or dropped file to the form input.
    try {
      const transfer = new DataTransfer();

      transfer.items.add(file);
      imageInput.files = transfer.files;
    } catch (error) {
      // A browser that cannot assign dropped files may still
      // support normal selection through the file input.
      if (!imageInput.files || imageInput.files.length === 0) {
        showFileError(
          "Your browser could not attach this dropped file. Please use Browse instead."
        );
        return;
      }
    }

    releasePreviewUrl();

    currentPreviewUrl = URL.createObjectURL(file);

    if (previewImg) {
      previewImg.src = currentPreviewUrl;
      previewImg.alt = "Selected medical image preview";
    }

    if (previewName) {
      previewName.textContent =
        file.name + " (" + formatBytes(file.size) + ")";
    }

    if (dropIdle) {
      dropIdle.style.display = "none";
    }

    if (dropPreview) {
      dropPreview.style.display = "flex";
    }

    dropZone.style.borderStyle = "solid";
    dropZone.style.borderColor = "var(--accent)";
  }

  // =========================================================
  // 07. IMAGE INPUT EVENTS
  // =========================================================

  if (dropZone && imageInput) {

    const browseTrigger = document.getElementById("dropBrowse");

    // If Browse is a label associated with the input,
    // its native label behavior opens the picker.
    // Avoid calling imageInput.click() a second time.
    if (browseTrigger &&
        browseTrigger.tagName !== "LABEL") {

      browseTrigger.addEventListener("click", (event) => {
        event.stopPropagation();
        imageInput.click();
      });
    }

    // Open picker when the user clicks the upload area.
    dropZone.addEventListener("click", (event) => {
      if (
        event.target.closest("#removeBtn") ||
        event.target.closest("#dropBrowse") ||
        event.target === imageInput
      ) {
        return;
      }

      imageInput.click();
    });

    // Handle normal file selection.
    imageInput.addEventListener("change", () => {
      const file = imageInput.files &&
        imageInput.files[0];

      if (file) {
        handleFile(file);
      }
    });

    // Drag over.
    dropZone.addEventListener("dragover", (event) => {
      event.preventDefault();
      dropZone.classList.add("drag-over");
    });

    // Drag leave.
    dropZone.addEventListener("dragleave", (event) => {
      if (!dropZone.contains(event.relatedTarget)) {
        dropZone.classList.remove("drag-over");
      }
    });

    // Drop.
    dropZone.addEventListener("drop", (event) => {
      event.preventDefault();

      dropZone.classList.remove("drag-over");

      const file =
        event.dataTransfer &&
        event.dataTransfer.files &&
        event.dataTransfer.files[0];

      if (file) {
        handleFile(file);
      }
    });

    // Remove selected image.
    if (removeBtn) {
      removeBtn.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();

        clearImage();
      });
    }
  }

  // =========================================================
  // 08. FORM SUBMISSION AND LOADING PIPELINE
  // =========================================================

  if (form) {
    form.addEventListener("submit", (event) => {

      const symptoms = textarea
        ? textarea.value.trim()
        : "";

      // Let browser validation handle empty required fields.
      if (!symptoms) {
        return;
      }

      // Prevent repeated submissions.
      if (form.dataset.submitting === "true") {
        event.preventDefault();
        return;
      }

      form.dataset.submitting = "true";

      // Show loading interface.
      if (loadingOverlay) {
        loadingOverlay.classList.add("visible");
        loadingOverlay.setAttribute("aria-hidden", "false");
      }

      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.setAttribute("aria-busy", "true");
      }

      // Animate pipeline stages.
      const stepIds = [
        "ls1",
        "ls2",
        "ls3",
        "ls4",
        "ls5"
      ];

      let currentStep = 0;

      function advancePipeline() {
        if (currentStep > 0) {
          const previous = document.getElementById(
            stepIds[currentStep - 1]
          );

          if (previous) {
            previous.classList.remove("active");
            previous.classList.add("done");
          }
        }

        if (currentStep < stepIds.length) {
          const current = document.getElementById(
            stepIds[currentStep]
          );

          if (current) {
            current.classList.add("active");
          }

          currentStep++;

          if (currentStep < stepIds.length) {
            window.setTimeout(advancePipeline, 700);
          }
        }
      }

      window.setTimeout(advancePipeline, 250);
    });
  }

  // =========================================================
  // 09. RESULT BAR ANIMATIONS
  // =========================================================

  const barFills = document.querySelectorAll(
    ".diag-bar-fill[data-width]"
  );

  barFills.forEach((bar, index) => {
    const rawWidth = Number(bar.dataset.width);

    const targetWidth = Number.isFinite(rawWidth)
      ? Math.min(100, Math.max(0, rawWidth))
      : 0;

    bar.style.width = "0%";

    window.setTimeout(() => {
      bar.style.width = targetWidth + "%";
    }, 200 + index * 150);
  });

  // Primary result bar.
  const primaryFill = document.querySelector(
    ".primary-bar-fill"
  );

  if (primaryFill) {
    const rawWidth = parseFloat(
      primaryFill.style.width
    );

    const targetWidth = Number.isFinite(rawWidth)
      ? Math.min(100, Math.max(0, rawWidth))
      : 0;

    primaryFill.style.width = "0%";

    window.setTimeout(() => {
      primaryFill.style.width = targetWidth + "%";
    }, 150);
  }

  // =========================================================
  // 10. CLEANUP
  // =========================================================

  window.addEventListener("beforeunload", () => {
    releasePreviewUrl();
  });

});
