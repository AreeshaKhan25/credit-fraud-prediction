import { animate } from "motion/mini";

const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
const ease = [0.22, 1, 0.36, 1];

if (!motionPreference.matches) {
    document.querySelectorAll("[data-reveal]").forEach((element, index) => {
        animate(element, {
            opacity: [0.4, 1],
            transform: ["translateY(12px)", "translateY(0)"],
        }, { duration: 0.46, delay: index * 0.055, ease });
    });

    animate(".cards", {
        opacity: [0, 1],
        transform: ["translateY(22px) scale(0.93)", "translateY(0) scale(1)"],
    }, { duration: 0.78, ease });

    document.querySelectorAll(".signal-bars span").forEach((bar, index) => {
        animate(bar, { transform: ["scaleY(0.12)", "scaleY(1)"] },
            { duration: 0.48, delay: 0.12 + index * 0.045, ease });
    });

    const optionalFields = document.querySelector(".advanced");
    optionalFields?.addEventListener("toggle", () => {
        if (optionalFields.open && !motionPreference.matches) {
            animate(optionalFields.querySelector(".component-fields"), {
                opacity: [0.4, 1],
                transform: ["translateY(-6px)", "translateY(0)"],
            }, { duration: 0.28, ease });
        }
    });

    const score = document.querySelector(".score-fill");
    if (score) {
        animate(score, { transform: ["scaleX(0)", "scaleX(1)"] },
            { duration: 0.72, delay: 0.15, ease });
    }
}