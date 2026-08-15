// ============================================================
// SiliconVision Frontend
// ============================================================

const API_URL = "http://127.0.0.1:8000";


// ============================================================
// Restoration Mode Elements
// ============================================================

const restoreModeButton =
    document.getElementById("restore-mode");

const evaluateModeButton =
    document.getElementById("evaluate-mode");

const restoreSection =
    document.getElementById("restore-section");

const evaluationSection =
    document.getElementById("evaluation-section");


// ============================================================
// Restoration Elements
// ============================================================

const fileInput =
    document.getElementById("file-input");

const dropZone =
    document.getElementById("drop-zone");


// ============================================================
// Evaluation Elements
// ============================================================

const degradedFileInput =
    document.getElementById(
        "degraded-file-input"
    );

const cleanFileInput =
    document.getElementById(
        "clean-file-input"
    );

const degradedFileName =
    document.getElementById(
        "degraded-file-name"
    );

const cleanFileName =
    document.getElementById(
        "clean-file-name"
    );

const evaluateButton =
    document.getElementById(
        "evaluate-button"
    );


// ============================================================
// Common Elements
// ============================================================

const loading =
    document.getElementById("loading");

const loadingText =
    document.getElementById("loading-text");

const results =
    document.getElementById("results");

const inputPreview =
    document.getElementById("input-preview");

const restoredPreview =
    document.getElementById("restored-preview");

const psnrElement =
    document.getElementById("psnr");

const ssimElement =
    document.getElementById("ssim");

const lpipsElement =
    document.getElementById("lpips");

const inferenceElement =
    document.getElementById("inference");

const improvementBox =
    document.getElementById(
        "improvement-box"
    );

const psnrImprovement =
    document.getElementById(
        "psnr-improvement"
    );

const ssimImprovement =
    document.getElementById(
        "ssim-improvement"
    );

const lpipsImprovement =
    document.getElementById(
        "lpips-improvement"
    );

const metricNote =
    document.getElementById(
        "metric-note"
    );

const newImageButton =
    document.getElementById(
        "new-image"
    );
const downloadButton =
    document.getElementById(
        "download-button"
    );


// ============================================================
// MODE SWITCHING
// ============================================================

restoreModeButton.addEventListener(
    "click",
    function () {

        resetResults();

        restoreModeButton.classList.add(
            "active"
        );

        evaluateModeButton.classList.remove(
            "active"
        );

        restoreSection.classList.remove(
            "hidden"
        );

        evaluationSection.classList.add(
            "hidden"
        );

    }
);

evaluateModeButton.addEventListener(
    "click",
    function () {

        resetResults();

        evaluateModeButton.classList.add(
            "active"
        );

        restoreModeButton.classList.remove(
            "active"
        );

        evaluationSection.classList.remove(
            "hidden"
        );

        restoreSection.classList.add(
            "hidden"
        );

    }
);

// ============================================================
// RESTORATION MODE
// ============================================================

fileInput.addEventListener(
    "change",
    function () {

        const file =
            fileInput.files[0];

        if (file) {

            restoreImage(file);

        }

    }
);


// ============================================================
// Drag & Drop
// ============================================================

dropZone.addEventListener(
    "dragover",
    function (event) {

        event.preventDefault();

        dropZone.style.borderColor =
            "rgba(87, 218, 199, 0.95)";

        dropZone.style.background =
            "rgba(20, 70, 75, 0.35)";

    }
);


dropZone.addEventListener(
    "dragleave",
    function () {

        dropZone.style.borderColor =
            "rgba(87, 218, 199, 0.45)";

        dropZone.style.background =
            "";

    }
);


dropZone.addEventListener(
    "drop",
    function (event) {

        event.preventDefault();

        dropZone.style.borderColor =
            "rgba(87, 218, 199, 0.45)";

        dropZone.style.background =
            "";

        const file =
            event.dataTransfer.files[0];

        if (!file) {

            return;

        }


        if (!file.type.startsWith("image/")) {

            alert(
                "Please upload a valid image file."
            );

            return;

        }


        restoreImage(file);

    }
);


// ============================================================
// Restore Image
// ============================================================

async function restoreImage(file) {

    showLoading(
        "SiliconVision is restoring your image..."
    );


    inputPreview.src =
        URL.createObjectURL(file);


    const formData =
        new FormData();


    formData.append(
        "file",
        file
    );


    try {

        const response =
            await fetch(
                `${API_URL}/restore`,
                {
                    method: "POST",
                    body: formData
                }
            );


        if (!response.ok) {

            throw new Error(
                "Restoration request failed."
            );

        }


        const imageBlob =
            await response.blob();


        const restoredURL =
            URL.createObjectURL(
                imageBlob
            );


        restoredPreview.src =
            restoredURL;

downloadButton.href = restoredURL;
downloadButton.download = "siliconvision_restored.png";

        const inferenceTime =
            response.headers.get(
                "X-Inference-Time-ms"
            );


        if (inferenceTime) {

            inferenceElement.textContent =
                `${Number(inferenceTime).toFixed(2)} ms`;

        } else {

            inferenceElement.textContent =
                "N/A";

        }


        // No ground truth in restoration mode
        psnrElement.textContent = "N/A";

        ssimElement.textContent = "N/A";

        lpipsElement.textContent = "N/A";


        improvementBox.classList.add(
            "hidden"
        );


        metricNote.innerHTML =
            "<strong>Demo Mode:</strong> " +
            "PSNR, SSIM and LPIPS require a clean " +
            "ground-truth reference image.";


        showResults();

    }


    catch (error) {

        console.error(
            error
        );


        hideLoading();

        dropZone.classList.remove(
            "hidden"
        );


        alert(
            "Could not restore image.\n\n" +
            error.message
        );

    }

}


// ============================================================
// Evaluation File Selection
// ============================================================

degradedFileInput.addEventListener(
    "change",
    function () {

        const file =
            degradedFileInput.files[0];

        if (file) {

            degradedFileName.textContent =
                file.name;

        }

    }
);


cleanFileInput.addEventListener(
    "change",
    function () {

        const file =
            cleanFileInput.files[0];

        if (file) {

            cleanFileName.textContent =
                file.name;

        }

    }
);


// ============================================================
// Run Evaluation
// ============================================================

evaluateButton.addEventListener(
    "click",
    function () {

        const degradedFile =
            degradedFileInput.files[0];

        const cleanFile =
            cleanFileInput.files[0];


        if (!degradedFile) {

            alert(
                "Please select a degraded image."
            );

            return;

        }


        if (!cleanFile) {

            alert(
                "Please select a clean reference image."
            );

            return;

        }


        evaluateImages(
            degradedFile,
            cleanFile
        );

    }
);


// ============================================================
// Evaluate Images
// ============================================================

async function evaluateImages(
    degradedFile,
    cleanFile
) {

    showLoading(
        "SiliconVision is evaluating restoration quality..."
    );


    inputPreview.src =
        URL.createObjectURL(
            degradedFile
        );


    const formData =
        new FormData();


    formData.append(
        "degraded_file",
        degradedFile
    );


    formData.append(
        "clean_file",
        cleanFile
    );


    try {

        const response =
            await fetch(
                `${API_URL}/evaluate`,
                {
                    method: "POST",
                    body: formData
                }
            );


        if (!response.ok) {

            let message =
                "Evaluation request failed.";

            try {

                const errorData =
                    await response.json();

                if (errorData.detail) {

                    message =
                        errorData.detail;

                }

            }
            catch (error) {

                // Ignore parsing error

            }


            throw new Error(
                message
            );

        }


        const data =
            await response.json();


        // ----------------------------------------------------
        // Restored image
        // ----------------------------------------------------

        restoredPreview.src =
            "data:image/png;base64," +
            data.restored_image_base64;

downloadButton.href =
    restoredPreview.src;

downloadButton.download =
    "siliconvision_evaluated_restored.png";

        // ----------------------------------------------------
        // Restored metrics
        // ----------------------------------------------------

        psnrElement.textContent =
            `${data.restored.psnr.toFixed(4)} dB`;


        ssimElement.textContent =
            data.restored.ssim.toFixed(6);


        lpipsElement.textContent =
            data.restored.lpips.toFixed(6);


        inferenceElement.textContent =
            `${data.inference_time_ms.toFixed(2)} ms`;


        // ----------------------------------------------------
        // Improvements
        // ----------------------------------------------------

        psnrImprovement.textContent =
            formatChange(
                data.improvement.psnr,
                " dB"
            );


        ssimImprovement.textContent =
            formatChange(
                data.improvement.ssim,
                ""
            );


        lpipsImprovement.textContent =
            formatChange(
                data.improvement.lpips,
                ""
            );


        improvementBox.classList.remove(
            "hidden"
        );


        metricNote.innerHTML =
            "<strong>Evaluation Mode:</strong> " +
            "Metrics compare the AI-restored image " +
            "against the supplied clean reference.";


        showResults();

    }


    catch (error) {

        console.error(
            error
        );


        hideLoading();

        evaluationSection.classList.remove(
            "hidden"
        );


        alert(
            "Evaluation failed.\n\n" +
            error.message
        );

    }

}


// ============================================================
// Format metric changes
// ============================================================

function formatChange(
    value,
    suffix
) {

    const sign =
        value >= 0
            ? "+"
            : "";

    return (
        sign +
        value.toFixed(6) +
        suffix
    );

}


// ============================================================
// Loading
// ============================================================

function showLoading(
    message
) {

    loadingText.textContent =
        message;

    loading.classList.remove(
        "hidden"
    );

    results.classList.add(
        "hidden"
    );

    restoreSection.classList.add(
        "hidden"
    );

    evaluationSection.classList.add(
        "hidden"
    );

}


function hideLoading() {

    loading.classList.add(
        "hidden"
    );

}


// ============================================================
// Show Results
// ============================================================

function showResults() {

    hideLoading();

    results.classList.remove(
        "hidden"
    );


    results.scrollIntoView({
        behavior: "smooth",
        block: "start"
    });

}


// ============================================================
// Reset
// ============================================================

function resetResults() {

    results.classList.add(
        "hidden"
    );

    loading.classList.add(
        "hidden"
    );


    restoreSection.classList.remove(
        "hidden"
    );


    evaluationSection.classList.add(
        "hidden"
    );


    improvementBox.classList.add(
        "hidden"
    );


    psnrElement.textContent =
        "—";

    ssimElement.textContent =
        "—";

    lpipsElement.textContent =
        "—";

    inferenceElement.textContent =
        "—";


    degradedFileName.textContent =
        "No image selected";

    cleanFileName.textContent =
        "No image selected";


    degradedFileInput.value =
        "";

    cleanFileInput.value =
        "";

}


// ============================================================
// New Analysis
// ============================================================

newImageButton.addEventListener(
    "click",
    function () {

        resetResults();

        window.scrollTo({
            top: 0,
            behavior: "smooth"
        });

    }
);