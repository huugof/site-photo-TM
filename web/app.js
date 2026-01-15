const projectSelect = document.getElementById("projectSelect");
const reloadTracksBtn = document.getElementById("reloadTracks");
const trackList = document.getElementById("trackList");
const mainImage = document.getElementById("mainImage");
const timelineSlider = document.getElementById("timelineSlider");
const timelineMeta = document.getElementById("timelineMeta");
const viewerBody = document.getElementById("viewerBody");
const viewerEmpty = document.getElementById("viewerEmpty");
const prevBtn = document.getElementById("prevBtn");
const nextBtn = document.getElementById("nextBtn");
const pinBtn = document.getElementById("pinTrack");
const photoIdInput = document.getElementById("photoIdInput");
const loadPhotoBtn = document.getElementById("loadPhoto");
const photoDetails = document.getElementById("photoDetails");

let currentTrack = null;
let currentNodes = [];
let currentIndex = 0;
let currentPhotoId = null;

async function loadProjects() {
  const res = await fetch("/api/projects");
  const data = await res.json();
  projectSelect.innerHTML = "";
  data.projects.forEach((name) => {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = name;
    projectSelect.appendChild(option);
  });
  if (data.projects.length) {
    await loadTracks();
  }
}

async function loadTracks() {
  const project = projectSelect.value;
  if (!project) return;
  const res = await fetch(`/api/projects/${project}/tracks`);
  const data = await res.json();
  trackList.innerHTML = "";
  data.tracks.forEach((track) => {
    const card = document.createElement("div");
    card.className = "track-card";
    card.innerHTML = `
      <img src="/api/photos/${track.rep_photo_id}/file" alt="thumb" />
      <div>
        <div>Track #${track.track_id}${track.is_pinned ? " (Pinned)" : ""}</div>
        <div class="meta">${track.start_date} → ${track.end_date}</div>
      </div>
    `;
    card.onclick = () => loadTrack(track.track_id);
    trackList.appendChild(card);
  });
}

async function loadTrack(trackId) {
  const res = await fetch(`/api/tracks/${trackId}`);
  const data = await res.json();
  currentTrack = trackId;
  currentNodes = data.nodes;
  currentIndex = 0;
  viewerBody.classList.remove("hidden");
  viewerEmpty.classList.add("hidden");
  timelineSlider.max = currentNodes.length - 1;
  timelineSlider.value = 0;
  renderTrackStrip(currentNodes);
  updateViewer();
}

function updateViewer() {
  const node = currentNodes[currentIndex];
  if (!node) return;
  currentPhotoId = node.photo_id;
  mainImage.src = `/api/photos/${node.photo_id}/file`;
  timelineMeta.textContent = `${node.visit_date} (index ${currentIndex + 1}/${currentNodes.length}) | Photo ID: ${node.photo_id}`;
  highlightTrackIndex(currentIndex);
  timelineSlider.value = currentIndex;
}

function renderTrackStrip(nodes) {
  let strip = document.getElementById("trackStrip");
  if (!strip) {
    strip = document.createElement("div");
    strip.id = "trackStrip";
    strip.className = "track-strip";
    viewerBody.prepend(strip);
  }
  strip.innerHTML = "";
  nodes.forEach((node, idx) => {
    const photos = node.photos && node.photos.length ? node.photos : [{ photo_id: node.photo_id }];
    photos.forEach((photo) => {
      const img = document.createElement("img");
      img.src = `/api/photos/${photo.photo_id}/file`;
      img.alt = `Track index ${idx + 1} photo ${photo.photo_id}`;
      img.dataset.index = String(idx);
      img.onclick = () => {
        currentIndex = idx;
        currentPhotoId = photo.photo_id;
        mainImage.src = img.src;
        timelineMeta.textContent = `${currentNodes[currentIndex].visit_date} (index ${currentIndex + 1}/${currentNodes.length}) | Photo ID: ${photo.photo_id}`;
        highlightTrackIndex(currentIndex);
        timelineSlider.value = currentIndex;
      };
      strip.appendChild(img);
    });
  });
}

function highlightTrackIndex(idx) {
  const strip = document.getElementById("trackStrip");
  if (!strip) return;
  Array.from(strip.children).forEach((child) => {
    const isActive = Number(child.dataset.index) === idx;
    child.classList.toggle("active", isActive);
  });
}

function renderClusterThumbs() {}

prevBtn.onclick = () => {
  if (currentIndex > 0) {
    currentIndex -= 1;
    updateViewer();
  }
};

nextBtn.onclick = () => {
  if (currentIndex < currentNodes.length - 1) {
    currentIndex += 1;
    updateViewer();
  }
};

timelineSlider.oninput = (e) => {
  currentIndex = Number(e.target.value);
  updateViewer();
};

pinBtn.onclick = async () => {
  if (!currentPhotoId) return;
  const res = await fetch(`/api/photos/${currentPhotoId}/pin`, { method: "POST" });
  if (res.ok) {
    await loadTracks();
  }
};

loadPhotoBtn.onclick = async () => {
  const photoId = photoIdInput.value.trim();
  if (!photoId) return;
  const res = await fetch(`/api/photos/${photoId}`);
  if (!res.ok) {
    photoDetails.textContent = "Photo not found.";
    return;
  }
  const data = await res.json();
  photoDetails.textContent = `Photo ${data.photo_id} | ${data.captured_at} | ${data.lens_bucket}`;
  currentPhotoId = data.photo_id;
};

reloadTracksBtn.onclick = loadTracks;

loadProjects();
