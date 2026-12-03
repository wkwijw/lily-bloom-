
const flower = document.getElementById("flower");
const replay = document.getElementById("replay");
const stageText = document.getElementById("stageText");

const captions = [
    { at: 0, text: "A new beginning" },
    { at: 18, text: "Reaching for the light" },
    { at: 42, text: "A little bud of possibility" },
    { at: 66, text: "Learning to unfold" },
    { at: 92, text: "Becoming" }
];

function replayBloom() {

    // Reload the GIF so its animation starts again.
    flower.src = `assets/lily-bloom.gif?replay=${Date.now()}`;

    stageText.textContent = captions[0].text;

    let frame = 0;

    const timer = window.setInterval(() => {

        frame += 1;

        const current = captions
            .filter(item => item.at <= frame)
            .at(-1);

        if (current) {
            stageText.textContent = current.text;
        }

        if (frame >= 119) {
            window.clearInterval(timer);
        }

    }, 62);

}

replay.addEventListener("click", replayBloom);
