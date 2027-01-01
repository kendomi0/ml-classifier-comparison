const themes = {
    "black": "dark", 
    "wireframe": "light"
};

const types = {
    tier: "tiers",
    scatter: "plot"
}

function setPlotImages(plotType, plot, plotDir, dataset) {
    const datasetUnderscores = dataset.replaceAll(" ", "_");
    const currentTheme = document.documentElement.getAttribute('data-theme');
    const theme = themes[currentTheme]
    plot.src =`${plotDir}/${datasetUnderscores}_${types[plotType]}_${theme}.png`
}


export function setAllPlots(plotType) {
    const datasets = ["noisy circles", "noisy moons", "blobs", "anisotropic", "varied"]
    const userPreference = window.matchMedia('(prefers-color-scheme: dark)');
    const themeToggle = document.querySelector('#theme-toggle');

    const plotDirs = {
        "scatter": "./static/images/plots",
        "tier": "../../static/images/plots/tier_plots"
    }
    const plotDir = plotDirs[plotType]

    const isScatter = plotType == "scatter"
    const isTier = plotType == "tier"
    datasets.forEach((dataset) => {
        const datasetHyphens = dataset.replaceAll(" ", "-");
        if (isScatter && document.getElementById(`${datasetHyphens}-modal`)) {
            const modal = document.getElementById(`${datasetHyphens}-modal`);
            const modalIcon = document.getElementById(`${datasetHyphens}-icon`);
            const modalClose = modal.querySelector('.modal-close');
            const plot = modal.querySelector('.plot');

            setPlotImages("scatter", plot, plotDir, dataset);

            themeToggle.addEventListener('change', () => {
                setPlotImages("scatter", plot, plotDir, dataset);
            })

            userPreference.addEventListener('change', () => {
                setPlotImages("scatter", plot, plotDir, dataset);
            })

            modalIcon.addEventListener('click', (event) => {
                event.stopPropagation();
                event.preventDefault();
                modal.showModal();
            })

            modal.addEventListener('click', (event) => {
                event.stopPropagation();
                event.preventDefault();
            });

            modalClose.addEventListener('click', () => {
                modal.close();
            })
        }
        if (isTier && document.querySelector(`.${datasetHyphens}-tier-plot`)) {
            const plot = document.querySelector(`.${datasetHyphens}-tier-plot`);

            setPlotImages("tier", plot, plotDir, dataset);

            themeToggle.addEventListener('change', () => {
                setPlotImages("tier", plot, plotDir, dataset);
            })

            userPreference.addEventListener('change', () => {
                setPlotImages("tier", plot, plotDir, dataset);
            })
        }
    })
}
