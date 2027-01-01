const plotDir = "../../static/images/plots/tier_plots"

const datasets = ["noisy circles", "noisy moons", "blobs", "anisotropic", "varied"]

const userPreference = window.matchMedia('(prefers-color-scheme: dark)');

const themeToggle = document.querySelector('#theme-toggle')

const themes = {
    "black": "dark", 
    "wireframe": "light"
};

function setPlotTheme(plot, dataset) {
    const datasetUnderscores = dataset.replaceAll(" ", "_");
    const currentTheme = document.documentElement.getAttribute('data-theme');
    const theme = themes[currentTheme]
    plot.src =`${plotDir}/${datasetUnderscores}_tiers_${theme}.png`
}

datasets.forEach((dataset) => {
    const datasetHyphens = dataset.replaceAll(" ", "-");
    const plot = document.querySelector(`.${datasetHyphens}-tier-plot`);

    setPlotTheme(plot, dataset);

    themeToggle.addEventListener('change', () => {
        setPlotTheme(plot, dataset);
    })

    userPreference.addEventListener('change', () => {
        setPlotTheme(plot, dataset);
    })
})
