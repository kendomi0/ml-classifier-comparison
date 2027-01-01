import { setAllPlots } from "./setting-images.js";

import { showSomeAndHideOthers } from "./utils.js";

setAllPlots("tier");

const views = document.querySelector(".views");

views.addEventListener('change', (event) => {
    const value = event.target.value
    const elsToShow = document.querySelectorAll(`.${value}-collapsible`)
    const viewCollapsibles = document.querySelectorAll(".view-collapsible");
    const elsToHide = [...viewCollapsibles].filter(el => !el.classList.contains(`${value}-collapsible`));
    showSomeAndHideOthers(elsToShow, elsToHide)
})
