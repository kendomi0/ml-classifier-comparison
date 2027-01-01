export function hideElement(el) {
    el.classList.add("hidden");
}

export function showElement(el) {
    el.classList.remove("hidden");
}

export function showSomeAndHideOthers(elsToShow, elsToHide) {
    elsToShow.forEach((el) =>
        showElement(el)
    )
    elsToHide.forEach((el) =>
        hideElement(el)
    )
}