import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// ComfyUI 以節點 class key 註冊；顯示名稱（"Load Video (logic lite)"）可自由改名，不影響這裡。
const NODE_ID = "LoadVideoLogicLite";
const PREVIEW = Symbol("logicLiteLoadVideoPreview");
const UPLOADING = Symbol("logicLiteLoadVideoUploading");
const VIDEO_FILE = /\.(webm|mp4|mkv|gif|mov)$/i;

function videoWidget(node) {
    return node.widgets?.find(widget => widget.name === "video");
}

function rememberVideo(widget, selected) {
    const values = widget.options.values ?? [];
    if (selected && !values.includes(selected)) widget.options.values = [...values, selected];
}

function resizeNode(node) {
    node.setSize([node.size[0], node.computeSize()[1]]);
    node.setDirtyCanvas(true, true);
}

function previewUrl(name) {
    // "name [input]" 與子資料夾都可由 /view 解析；影片直接來自 input，不經 VHS 的路由。
    const clean = name.replace(/ \[input\]$/, "");
    const slash = clean.lastIndexOf("/");
    const params = new URLSearchParams({
        filename: slash < 0 ? clean : clean.slice(slash + 1),
        subfolder: slash < 0 ? "" : clean.slice(0, slash),
        type: "input",
    });
    return api.apiURL(`/view?${params}`);
}

function ensurePreview(node) {
    if (node[PREVIEW]) return node[PREVIEW];
    const container = document.createElement("div");
    const video = document.createElement("video");
    video.loop = video.muted = video.playsInline = video.autoplay = true;
    video.controls = true;
    Object.assign(video.style, {display: "block", width: "100%", height: "auto"});
    container.append(video);
    const state = {container, video, source: undefined};
    const height = () => {
        const padding = (state.widget?.margin ?? 10) * 2;
        const width = Math.max(1, node.size[0] - padding);
        return padding + (state.source ? width * (video.videoHeight / video.videoWidth || 9 / 16) : 0);
    };
    state.widget = node.addDOMWidget("videopreview", "preview", container, {
        serialize: false, hideOnZoom: false, getMinHeight: height, getMaxHeight: height,
    });
    video.addEventListener("loadedmetadata", () => resizeNode(node));
    video.addEventListener("error", () => {
        // 瀏覽器不支援的編碼（例如部分 mkv／HEVC）只是沒有預覽，不影響執行。
        state.container.hidden = state.widget.hidden = true;
        resizeNode(node);
    });
    node[PREVIEW] = state;
    return state;
}

function refreshPreview(node) {
    const widget = videoWidget(node);
    const name = widget?.value;
    const state = name ? ensurePreview(node) : node[PREVIEW];
    if (!state) return;
    const source = name ? previewUrl(String(name)) : undefined;
    if (source === state.source) return;
    state.source = source;
    if (source) {
        state.video.src = source;
        state.container.hidden = state.widget.hidden = false;
    } else {
        state.video.pause();
        state.video.removeAttribute("src");
        state.video.load();
        state.container.hidden = state.widget.hidden = true;
    }
    resizeNode(node);
}

function releasePreview(node) {
    const state = node[PREVIEW];
    if (!state) return;
    state.video.pause();
    state.video.removeAttribute("src");
    state.video.load();
    state.container.replaceChildren();
    delete node[PREVIEW];
}

function acceptsDrop(files) {
    return files.length === 1 && (VIDEO_FILE.test(files[0].name) || files[0].type?.startsWith("video/"));
}

function uploadFile(file, onProgress) {
    return new Promise((resolve, reject) => {
        const form = new FormData();
        form.append("image", file);
        form.append("type", "input");
        form.append("overwrite", "false");
        const xhr = new XMLHttpRequest();
        xhr.open("POST", api.apiURL("/upload/image"));
        if (api.user) xhr.setRequestHeader("Comfy-User", api.user);
        xhr.responseType = "json";
        xhr.upload.onprogress = event => {
            if (event.lengthComputable && event.total) onProgress(event.loaded / event.total);
        };
        xhr.onload = () => {
            if (xhr.status >= 200 && xhr.status < 300 && xhr.response?.name) resolve(xhr.response);
            else reject(new Error(`上傳失敗：HTTP ${xhr.status}`));
        };
        xhr.onerror = xhr.onabort = () => reject(new Error("上傳連線中斷"));
        xhr.send(form);
    });
}

async function uploadVideo(node, files) {
    if (!files.length || node[UPLOADING]) return;
    node[UPLOADING] = true;
    const reportProgress = value => {
        node.progress = value;
        node.setDirtyCanvas(true, false);
    };
    try {
        const saved = await uploadFile(files[0], reportProgress);
        // VHS 的清單只列 input 根目錄的檔案，所以上傳不使用子資料夾。
        const selected = [saved.subfolder, saved.name].filter(Boolean).join("/");
        const widget = videoWidget(node);
        if (widget) {
            rememberVideo(widget, selected);
            const previous = widget.value;
            widget.value = selected;
            widget.callback?.(selected, app.canvas, node);
            node.onWidgetChanged?.("video", selected, previous, widget);
            app.graph?.setDirtyCanvas(true, true);
        }
    } catch (error) {
        app.extensionManager?.toast?.add({severity: "error", summary: "影片上傳失敗", detail: error.message});
        console.error("影片上傳失敗", error);
    } finally {
        delete node[UPLOADING];
        reportProgress(undefined);
    }
}

app.registerExtension({
    name: "logiclite.LoadVideo",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_ID) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            this.addWidget("button", "上傳影片", null, () => {
                const input = document.createElement("input");
                input.type = "file";
                input.accept = "video/*,.gif,.mkv,.mov,.webm,.mp4";
                input.hidden = true;
                input.addEventListener("cancel", () => input.remove(), {once: true});
                input.onchange = async () => {
                    try {
                        await uploadVideo(this, Array.from(input.files ?? []));
                    } finally {
                        input.remove();
                    }
                };
                document.body.append(input);
                input.click();
            }, {serialize: false});
            const widget = videoWidget(this);
            if (widget) {
                const callback = widget.callback;
                widget.callback = (...args) => {
                    const value = callback?.apply(widget, args);
                    refreshPreview(this);
                    return value;
                };
            }
            const dragOver = this.onDragOver;
            this.onDragOver = function (event) {
                const transfer = event.dataTransfer;
                const files = Array.from(transfer?.files ?? []);
                // 拖曳途中瀏覽器不給檔名，實際檔案在 drop 時才檢查。
                if (files.length ? acceptsDrop(files) : Array.from(transfer?.types ?? []).includes("Files")) return true;
                return dragOver?.apply(this, arguments) ?? false;
            };
            const dragDrop = this.onDragDrop;
            this.onDragDrop = function (event) {
                const files = Array.from(event.dataTransfer?.files ?? []);
                if (!acceptsDrop(files)) return dragDrop?.apply(this, arguments) ?? false;
                event.preventDefault();
                event.stopPropagation();
                void uploadVideo(this, files);
                return true;
            };
            refreshPreview(this);
            return result;
        };
        const configured = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = configured?.apply(this, arguments);
            const widget = videoWidget(this);
            if (widget) rememberVideo(widget, widget.value);
            refreshPreview(this);
            return result;
        };
        const changed = nodeType.prototype.onWidgetChanged;
        nodeType.prototype.onWidgetChanged = function (name) {
            const result = changed?.apply(this, arguments);
            if (name === "video") refreshPreview(this);
            return result;
        };
        const removed = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            releasePreview(this);
            return removed?.apply(this, arguments);
        };
    },
});
