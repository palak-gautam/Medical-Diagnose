/**
 * MEDICAL DIAGNOSE
 * Image Classification Frontend Controller
 *
 * Handles:
 * 1. Task selection
 * 2. Required image upload
 * 3. File validation
 * 4. Image preview and removal
 * 5. Drag and drop
 * 6. Processing overlay
 * 7. Result score animations
 */

"use strict";

document.addEventListener("DOMContentLoaded", function () {

    const form = document.getElementById("diagnoseForm");
    const taskSelect = document.getElementById("taskSelect");

    const imageInput = document.getElementById("imageInput");
    const dropZone = document.getElementById("dropZone");
    const dropIdle = document.getElementById("dropIdle");
    const dropPreview = document.getElementById("dropPreview");

    const previewImg = document.getElementById("previewImg");
    const previewName = document.getElementById("previewName");
    const removeBtn = document.getElementById("removeBtn");

    const submitBtn = document.getElementById("submitBtn");
    const loadingOverlay = document.getElementById("loadingOverlay");

    const MAX_FILE_SIZE = 16 * 1024 * 1024;

    const ALLOWED_EXTENSIONS = [
        "jpg",
        "jpeg",
        "png",
        "bmp",
        "webp"
    ];

    const ALLOWED_MIME_TYPES = [
        "image/jpeg",
        "image/png",
        "image/bmp",
        "image/webp",
        "image/x-ms-bmp"
    ];

    const loadingSteps = [
        document.getElementById("ls1"),
        document.getElementById("ls2"),
        document.getElementById("ls3"),
        document.getElementById("ls4"),
        document.getElementById("ls5")
    ];

    let previewURL = null;
    let loadingTimer = null;
    let isSubmitting = false;


    // --------------------------------------------------
    // FILE VALIDATION
    // --------------------------------------------------

    function validateFile(file) {

        if (!file) {
            return "Please select a medical image.";
        }

        const extension = file.name
            .split(".")
            .pop()
            .toLowerCase();

        const validExtension =
            ALLOWED_EXTENSIONS.includes(extension);

        const validMime =
            !file.type || ALLOWED_MIME_TYPES.includes(file.type);

        if (!validExtension || !validMime) {
            return "Unsupported image format. Please use JPG, JPEG, PNG, BMP or WEBP.";
        }

        if (file.size <= 0) {
            return "The selected file is empty.";
        }

        if (file.size > MAX_FILE_SIZE) {
            return "Image size exceeds the 16 MB limit.";
        }

        return null;
    }


    // --------------------------------------------------
    // PREVIEW CLEANUP
    // --------------------------------------------------

    function clearPreviewURL() {

        if (previewURL) {
            URL.revokeObjectURL(previewURL);
            previewURL = null;
        }
    }


    // --------------------------------------------------
    // IMAGE PREVIEW
    // --------------------------------------------------

    function showPreview(file) {

        const error = validateFile(file);

        if (error) {
            alert(error);
            clearImage();
            return false;
        }

        clearPreviewURL();

        previewURL = URL.createObjectURL(file);

        previewImg.src = previewURL;
        previewName.textContent = file.name;

        dropIdle.style.display = "none";
        dropPreview.style.display = "block";

        dropZone.classList.add("has-image");

        return true;
    }


    // --------------------------------------------------
    // CLEAR IMAGE
    // --------------------------------------------------

    function clearImage() {

        clearPreviewURL();

        imageInput.value = "";

        previewImg.removeAttribute("src");
        previewName.textContent = "";

        dropPreview.style.display = "none";
        dropIdle.style.display = "block";

        dropZone.classList.remove("has-image");
        dropZone.classList.remove("drag-over");
    }


    // --------------------------------------------------
    // FILE INPUT CHANGE
    // --------------------------------------------------

    if (imageInput) {

        imageInput.addEventListener("change", function () {

            const file = imageInput.files[0];

            if (!file) {
                clearImage();
                return;
            }

            showPreview(file);
        });

    }


    // --------------------------------------------------
    // REMOVE IMAGE
    // --------------------------------------------------

    if (removeBtn) {

        removeBtn.addEventListener("click", function (event) {

            event.preventDefault();
            event.stopPropagation();

            clearImage();
        });

    }


    // --------------------------------------------------
    // DRAG AND DROP
    // --------------------------------------------------

    if (dropZone && imageInput) {

        ["dragenter", "dragover"].forEach(function (eventName) {

            dropZone.addEventListener(eventName, function (event) {

                event.preventDefault();
                event.stopPropagation();

                dropZone.classList.add("drag-over");
            });

        });


        ["dragleave", "dragend", "drop"].forEach(function (eventName) {

            dropZone.addEventListener(eventName, function (event) {

                event.preventDefault();
                event.stopPropagation();

                dropZone.classList.remove("drag-over");
            });

        });


        dropZone.addEventListener("drop", function (event) {

            const files = event.dataTransfer.files;

            if (!files || files.length === 0) {
                return;
            }

            const file = files[0];

            const error = validateFile(file);

            if (error) {
                alert(error);
                return;
            }

            try {

                const transfer = new DataTransfer();
                transfer.items.add(file);

                imageInput.files = transfer.files;

                showPreview(file);

            } catch (error) {

                alert(
                    "This browser could not attach the dropped file. Please use the browse files option."
                );

            }

        });


        dropZone.addEventListener("click", function (event) {

            if (
                event.target.closest("button") ||
                event.target.closest("label") ||
                event.target === imageInput
            ) {
                return;
            }

            imageInput.click();
        });

    }


    // --------------------------------------------------
    // LOADING OVERLAY
    // --------------------------------------------------

    function showLoading() {

        if (!loadingOverlay) {
            return;
        }

        loadingOverlay.classList.add("active");
        loadingOverlay.setAttribute("aria-hidden", "false");

        document.body.classList.add("is-loading");

        loadingSteps.forEach(function (step, index) {

            if (!step) return;

            step.classList.toggle("active", index === 0);
            step.classList.remove("completed");

        });

        let currentStep = 0;

        loadingTimer = window.setInterval(function () {

            if (currentStep >= loadingSteps.length - 1) {
                window.clearInterval(loadingTimer);
                return;
            }

            if (loadingSteps[currentStep]) {
                loadingSteps[currentStep].classList.remove("active");
                loadingSteps[currentStep].classList.add("completed");
            }

            currentStep++;

            if (loadingSteps[currentStep]) {
                loadingSteps[currentStep].classList.add("active");
            }

        }, 900);

    }


    // --------------------------------------------------
    // FORM VALIDATION AND SUBMISSION
    // --------------------------------------------------

    if (form) {

        form.addEventListener("submit", function (event) {

            if (isSubmitting) {
                event.preventDefault();
                return;
            }

            const selectedTask = taskSelect
                ? taskSelect.value
                : "";

            const selectedFile = imageInput &&
                imageInput.files.length > 0
                ? imageInput.files[0]
                : null;


            // Task validation
            if (!selectedTask) {

                event.preventDefault();

                alert("Please select an analysis category.");

                if (taskSelect) {
                    taskSelect.focus();
                }

                return;
            }


            // Image validation
            const fileError = validateFile(selectedFile);

            if (fileError) {

                event.preventDefault();

                alert(fileError);

                if (imageInput) {
                    imageInput.focus();
                }

                return;
            }


            // Browser-native form validation
            if (!form.checkValidity()) {

                event.preventDefault();
                form.reportValidity();

                return;
            }


            // Allow the browser to submit the multipart form.
            isSubmitting = true;

            if (submitBtn) {
                submitBtn.disabled = true;

                const buttonText = submitBtn.querySelector("span");

                if (buttonText) {
                    buttonText.textContent = "Processing image...";
                }
            }

            showLoading();

        });

    }


    // --------------------------------------------------
    // RESULT BAR ANIMATION
    // --------------------------------------------------

    const resultBars = document.querySelectorAll(
        ".diag-bar-fill[data-width]"
    );

    resultBars.forEach(function (bar) {

        const targetWidth = Math.min(
            100,
            Math.max(0, Number(bar.dataset.width) || 0)
        );

        requestAnimationFrame(function () {
            bar.style.width = targetWidth + "%";
        });

    });


    const primaryBar = document.querySelector(
        ".primary-bar-fill"
    );

    if (primaryBar) {

        const match = primaryBar.style.width.match(
            /([\d.]+)/
        );

        if (match) {
            const target = Math.min(
                100,
                Math.max(0, Number(match[1]))
            );

            primaryBar.style.width = "0%";

            requestAnimationFrame(function () {
                primaryBar.style.width = target + "%";
            });
        }

    }


    // --------------------------------------------------
    // CLEANUP
    // --------------------------------------------------

    window.addEventListener("beforeunload", function () {

        clearPreviewURL();

        if (loadingTimer) {
            window.clearInterval(loadingTimer);
        }

    });


    console.log("Medical Diagnose frontend initialized.");

});
