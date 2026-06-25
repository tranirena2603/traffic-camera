async function loadDetections() {

    try {

        const response = await fetch('/detections');
        const data = await response.json();

        const container =
            document.getElementById('cards-container');

        // Xóa dữ liệu cũ
        container.innerHTML = '';

        data.forEach(item => {

            container.innerHTML += `
                <div class="card glass-panel">

                    <img
                        src="${item.image}"
                        class="vehicle-image"
                        alt="Vehicle"
                    >

                    ${item.plate_image
                    ?
                    `
                        <img
                            src="${item.plate_image}"
                            class="plate-image"
                            alt="License Plate"
                        >
                        `
                    :
                    ''
                }

                    <div class="card-body">

                        <h3>${item.label.toUpperCase()}</h3>

                        <p>
                            <strong>Biển số:</strong>
                            ${item.plate_text || "Không đọc được"}
                        </p>

                        <p>
                            <strong>Confidence:</strong>
                            ${item.confidence}
                        </p>

                        <p>
                            <strong>Time:</strong>
                            ${item.time}
                        </p>

                    </div>

                </div>
            `;

        });

        addCardHover();

    }
    catch (error) {

        console.error(
            "Load detections error:",
            error
        );

    }

}

function addCardHover() {

    const cards =
        document.querySelectorAll(".card");

    cards.forEach(card => {

        card.onmouseenter = () => {

            card.style.borderColor =
                "#7bd0ff";

            card.style.transform =
                "translateY(-5px)";

        };

        card.onmouseleave = () => {

            card.style.borderColor =
                "#45464d";

            card.style.transform =
                "translateY(0)";

        };

    });

}

// Load lần đầu
loadDetections();

// Cập nhật mỗi giây
setInterval(
    loadDetections,
    1000
);