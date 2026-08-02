const videoPath = (path) => `assets/video/video%20压缩/${path}`;
const mp4FallbackPath = (path) => path.replace(/\.webm$/, ".mp4");

const primaryVideoGroups = [
  {
    title: "Dynamic Tapping",
    description: "Expert (50 demos) and augmented-data rollouts",
    videos: [
      { title: "Expert Success 1", category: "Expert (50 demos)", note: "Rollout clip", src: videoPath("已剪辑/动态敲/专家/成功1.webm") },
      { title: "Expert Success 2", category: "Expert (50 demos)", note: "Rollout clip", src: videoPath("已剪辑/动态敲/专家/成功2.webm") },
      { title: "1 Demo to 50 Success 1", category: "1 to 50", note: "Rollout clip", src: videoPath("已剪辑/动态敲/1增50/试验1.webm") },
      { title: "1 Demo to 50 Success 2", category: "1 to 50", note: "Rollout clip", src: videoPath("已剪辑/动态敲/1增50/试验2.webm") },
      { title: "1 Demo to 200 Success 1", category: "1 to 200", note: "Rollout clip", src: videoPath("已剪辑/动态敲/1增200/试验1.webm") },
      { title: "1 Demo to 200 Success 2", category: "1 to 200", note: "Rollout clip", src: videoPath("已剪辑/动态敲/1增200/试验2.webm") },
    ],
  },
  {
    title: "Belt Picking",
    description: "Expert (50 demos) and augmented-data rollouts",
    videos: [
      { title: "Expert Success 1", category: "Expert (50 demos)", note: "Rollout clip", src: videoPath("已剪辑/传送带/专家/成功1.webm") },
      { title: "Expert Success 2", category: "Expert (50 demos)", note: "Rollout clip", src: videoPath("已剪辑/传送带/专家/成功2.webm") },
      { title: "1 Demo to 50 Success 1", category: "1 to 50", note: "Rollout clip", src: videoPath("已剪辑/传送带/1增50/成功1.webm") },
      { title: "1 Demo to 50 Success 2", category: "1 to 50", note: "Rollout clip", src: videoPath("已剪辑/传送带/1增50/成功2.webm") },
      { title: "1 Demo to 200 Success 1", category: "1 to 200", note: "Rollout clip", src: videoPath("已剪辑/传送带/1增200/成功1.webm") },
      { title: "1 Demo to 200 Success 2", category: "1 to 200", note: "Rollout clip", src: videoPath("已剪辑/传送带/1增200/成功2.webm") },
    ],
  },
  {
    title: "Boat Loading",
    description: "Expert (50 demos) and augmented-data rollouts",
    videos: [
      { title: "Expert Success 1", category: "Expert (50 demos)", note: "Rollout clip", src: videoPath("已剪辑/小船/专家/成功1.webm") },
      { title: "Expert Failure 1", category: "Expert (50 demos)", note: "Rollout clip", src: videoPath("已剪辑/小船/专家/失败1.webm") },
      { title: "Expert Failure 2", category: "Expert (50 demos)", note: "Rollout clip", src: videoPath("已剪辑/小船/专家/失败2.webm") },
      { title: "1 Demo to 50 Success 1", category: "1 to 50", note: "Rollout clip", src: videoPath("已剪辑/小船/1增50/成功1.webm") },
      { title: "1 Demo to 50 Success 2", category: "1 to 50", note: "Rollout clip", src: videoPath("已剪辑/小船/1增50/成功2.webm") },
      { title: "1 Demo to 200 Success 1", category: "1 to 200", note: "Rollout clip", src: videoPath("已剪辑/小船/1增200/成功1.webm") },
      { title: "1 Demo to 200 Success 2", category: "1 to 200", note: "Rollout clip", src: videoPath("已剪辑/小船/1增200/成功2.webm") },
    ],
  },
  {
    title: "Bottle Catching",
    description: "Expert (50 demos) and augmented-data rollouts",
    videos: [
      { title: "Expert Success 1", category: "Expert (50 demos)", note: "Rollout clip", src: videoPath("已剪辑/抓瓶子/专家/成功1.webm") },
      { title: "Expert Success 2", category: "Expert (50 demos)", note: "Rollout clip", src: videoPath("已剪辑/抓瓶子/专家/成功2.webm") },
      { title: "1 Demo to 50 Success 1", category: "1 to 50", note: "Rollout clip", src: videoPath("已剪辑/抓瓶子/1增50/成功1.webm") },
      { title: "1 Demo to 50 Success 2", category: "1 to 50", note: "Rollout clip", src: videoPath("已剪辑/抓瓶子/1增50/成功2.webm") },
      { title: "1 Demo to 200 Success 1", category: "1 to 200", note: "Rollout clip", src: videoPath("已剪辑/抓瓶子/1增200/成功1.webm") },
      { title: "1 Demo to 200 Success 2", category: "1 to 200", note: "Rollout clip", src: videoPath("已剪辑/抓瓶子/1增200/成功2.webm") },
    ],
  },
];

const createVideoCard = (item) => {
  const card = document.createElement("article");
  card.className = "video-card";

  const video = document.createElement("video");
  video.className = "video-player";
  video.autoplay = true;
  video.controls = true;
  video.defaultMuted = true;
  video.muted = true;
  video.loop = true;
  video.playsInline = true;
  video.preload = item.preload || "metadata";
  video.setAttribute("aria-label", `${item.title} video`);

  const mp4Source = document.createElement("source");
  mp4Source.src = mp4FallbackPath(item.src);
  mp4Source.type = "video/mp4";

  const webmSource = document.createElement("source");
  webmSource.src = item.src;
  webmSource.type = "video/webm";

  video.append(mp4Source, webmSource, "Your browser does not support embedded videos.");

  const title = document.createElement("h4");
  title.textContent = item.title;

  card.append(video, title);

  if (item.note) {
    const note = document.createElement("p");
    note.textContent = item.note;
    card.append(note);
  }

  return card;
};

const playAutoplayVideos = (root = document) => {
  root.querySelectorAll("video[autoplay]").forEach((video) => {
    const playPromise = video.play();

    if (playPromise && typeof playPromise.catch === "function") {
      playPromise.catch(() => {});
    }
  });
};

const inferVideoOutcome = (video) => {
  const text = `${video.title} ${decodeURIComponent(video.src)}`.toLowerCase();
  const hasSuccess = text.includes("success") || text.includes("成功");
  const hasFailure = text.includes("failure") || text.includes("失败");

  if (text.includes("mixed") || (hasSuccess && hasFailure)) return "Mixed";
  if (hasSuccess) return "Success";
  if (hasFailure) return "Failure";
  return "Success";
};

const outcomeOrder = ["Success", "Failure", "Mixed"];

const groupVideosByCategory = (videos) => {
  const categories = [];

  videos.forEach((video) => {
    const title = video.category || "Videos";
    let category = categories.find((item) => item.title === title);

    if (!category) {
      category = { title, videos: [] };
      categories.push(category);
    }

    category.videos.push(video);
  });

  return categories;
};

const groupVideosByOutcome = (videos) => {
  const outcomes = [];

  videos.forEach((video) => {
    const title = inferVideoOutcome(video);
    let outcome = outcomes.find((item) => item.title === title);

    if (!outcome) {
      outcome = { title, videos: [] };
      outcomes.push(outcome);
    }

    outcome.videos.push(video);
  });

  return outcomes.sort((a, b) => outcomeOrder.indexOf(a.title) - outcomeOrder.indexOf(b.title));
};

const createOutcomeSection = (outcome, preload) => {
  const section = document.createElement("section");
  section.className = "video-outcome-group";

  const header = document.createElement("div");
  header.className = "video-outcome-header";

  const title = document.createElement("h6");
  title.textContent = outcome.title;

  header.append(title);

  const grid = document.createElement("div");
  grid.className = "video-grid";
  outcome.videos.forEach((item) => grid.append(createVideoCard({ ...item, preload })));

  section.append(header, grid);
  return section;
};

const createCategorySection = (category, preload) => {
  const section = document.createElement("section");
  section.className = "video-category-group";

  const header = document.createElement("div");
  header.className = "video-category-header";

  const title = document.createElement("h5");
  title.textContent = category.title;

  header.append(title);

  const outcomes = document.createElement("div");
  outcomes.className = "video-outcome-stack";
  groupVideosByOutcome(category.videos).forEach((outcome) => {
    outcomes.append(createOutcomeSection(outcome, preload));
  });

  section.append(header, outcomes);
  return section;
};

const renderVideoGroups = (selector, groups) => {
  const mount = document.querySelector(selector);
  if (!mount) return;

  mount.textContent = "";

  groups.forEach((group) => {
    const section = document.createElement("section");
    section.className = "video-task-group";

    const header = document.createElement("header");
    header.className = "video-group-header";

    const text = document.createElement("div");
    const title = document.createElement("h4");
    title.textContent = group.title;
    const description = document.createElement("p");
    description.textContent = group.description;
    text.append(title, description);

    header.append(text);

    const preload = "metadata";

    const categories = document.createElement("div");
    categories.className = "video-category-stack";
    groupVideosByCategory(group.videos).forEach((category) => {
      categories.append(createCategorySection(category, preload));
    });

    section.append(header, categories);
    mount.append(section);
  });
};

renderVideoGroups("#primary-video-gallery", primaryVideoGroups);

window.requestAnimationFrame(() => playAutoplayVideos());

document.querySelectorAll("[data-copy]").forEach((button) => {
  button.addEventListener("click", async () => {
    const selector = button.getAttribute("data-copy");
    const target = document.querySelector(selector);

    if (!target) return;

    const originalLabel = button.textContent;
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(target.textContent);
    } else {
      const range = document.createRange();
      const selection = window.getSelection();
      range.selectNodeContents(target);
      selection.removeAllRanges();
      selection.addRange(range);
      document.execCommand("copy");
      selection.removeAllRanges();
    }

    button.textContent = "Copied";

    window.setTimeout(() => {
      button.textContent = originalLabel;
    }, 1400);
  });
});
