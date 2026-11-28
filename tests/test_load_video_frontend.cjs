const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const file = path.join(__dirname, "../web_version/v2/load_video.js");
const source = fs.readFileSync(file, "utf8")
    .replace('import { app } from "../../scripts/app.js";', "const app = globalThis.__app;")
    .replace('import { api } from "../../scripts/api.js";', "const api = globalThis.__api;");
const NODE_ID = "LoadVideoLogicLite";

async function fixture(status = 200, installEarlierHook) {
    let extension;
    const elements = [];
    const uploads = [];
    const errors = [];
    const app = {
        registerExtension(value) { extension = value; },
        canvas: {},
        graph: {setDirtyCanvas() {}},
        extensionManager: {toast: {add(error) { errors.push(error); }}},
    };
    const api = {apiURL(value) { return `/prefix${value}`; }};
    class XMLHttpRequest {
        upload = {};
        open(method, url) { Object.assign(this, {method, url}); }
        send(body) {
            uploads.push({url: this.url, body});
            this.status = status;
            this.response = {name: body.values.get("image").name, subfolder: body.values.get("subfolder") ?? ""};
            queueMicrotask(() => this.onload());
        }
    }
    const document = {
        body: {append() {}},
        createElement(tag) {
            const element = {tag, style: {}, children: [], removed: false, events: {}, paused: false,
                append(value) { this.children.push(value); },
                replaceChildren() { this.children = []; },
                addEventListener(type, callback) { this.events[type] = callback; },
                click() { this.clicked = true; }, remove() { this.removed = true; },
                pause() { this.paused = true; }, removeAttribute(key) { delete this[key]; }, load() {},
            };
            elements.push(element);
            return element;
        },
    };
    class FormData {
        constructor() { this.values = new Map(); }
        append(key, value) { this.values.set(key, value); }
    }
    vm.runInNewContext(source, {__app: app, __api: api, document, FormData, XMLHttpRequest, URLSearchParams,
        console: {error() {}}}, {filename: file});
    class Node {
        constructor() {
            this.widgets = [{name: "video", value: "clip.mp4", options: {values: ["clip.mp4"]}, callback() { return "cb"; }},
                {name: "force_rate", value: 0}];
            this.dom = [];
            this.size = [320, 200];
        }
        onNodeCreated() { return "created"; }
        onConfigure() { return "configured"; }
        onWidgetChanged() { return "changed"; }
        onRemoved() { return "removed"; }
        addWidget(type, name, value, callback, options) {
            const widget = {type, name, value, callback, options};
            this.widgets.push(widget);
            return widget;
        }
        addDOMWidget(name, type, container, options) {
            const widget = {name, container, options, hidden: false};
            this.dom.push(widget);
            return widget;
        }
        computeSize() { return [320, 200]; }
        setSize(value) { this.size = value; }
        setDirtyCanvas() {}
    }
    installEarlierHook?.(Node);
    await extension.beforeRegisterNodeDef(Node, {name: NODE_ID});
    const other = class {};
    await extension.beforeRegisterNodeDef(other, {name: "VHS_LoadVideo"});
    return {Node, other, node: new Node(), elements, uploads, errors, extension};
}

test("只掛在自己的 class key，不碰 VHS 或其他節點", async () => {
    const {other, extension} = await fixture();
    assert.equal(extension.name, "logiclite.LoadVideo");
    assert.equal(other.prototype.onNodeCreated, undefined);
});

test("建立節點時加入上傳按鈕與預覽，預覽直接用 /view 讀 input", async () => {
    const {node, elements} = await fixture();
    assert.equal(node.onNodeCreated(), "created");
    const button = node.widgets.at(-1);
    assert.equal(button.name, "上傳影片");
    assert.equal(button.options.serialize, false);
    const preview = node.dom.find(widget => widget.name === "videopreview");
    assert.equal(preview.options.serialize, false);
    const video = preview.container.children[0];
    assert.equal(video.tag, "video");
    assert.equal(video.src, "/prefix/view?filename=clip.mp4&subfolder=&type=input");
    assert.ok(video.muted && video.loop && video.controls);
    assert.equal(preview.hidden, false);
    assert.equal(elements.filter(element => element.tag === "video").length, 1);
});

test("子資料夾與 [input] 標記會拆成 /view 參數", async () => {
    const {node} = await fixture();
    node.onNodeCreated();
    node.widgets[0].value = "folder/sub/a b.mov [input]";
    node.onWidgetChanged("video");
    const video = node.dom[0].container.children[0];
    assert.equal(video.src, "/prefix/view?filename=a+b.mov&subfolder=folder%2Fsub&type=input");
});

test("上傳走 ComfyUI /upload/image、不用子資料夾，成功後選中並更新預覽", async () => {
    const {node, elements, uploads} = await fixture();
    node.onNodeCreated();
    node.widgets.at(-1).callback();
    const input = elements.at(-1);
    assert.equal(input.type, "file");
    assert.ok(!input.multiple);
    input.files = [{name: "alpha.mov"}];
    await input.onchange();
    assert.equal(uploads[0].url, "/prefix/upload/image");
    assert.equal(uploads[0].body.values.get("type"), "input");
    assert.equal(uploads[0].body.values.get("overwrite"), "false");
    assert.ok(!uploads[0].body.values.has("subfolder"));
    assert.equal(node.widgets[0].value, "alpha.mov");
    assert.ok(node.widgets[0].options.values.includes("alpha.mov"));
    assert.equal(node.dom[0].container.children[0].src, "/prefix/view?filename=alpha.mov&subfolder=&type=input");
    assert.equal(node.progress, undefined);
    assert.equal(input.removed, true);
});

test("拖放單一影片會上傳；工作流、多檔或非影片交還原本的拖放處理", async () => {
    const forwarded = [];
    const {node, uploads} = await fixture(200, Node => {
        Node.prototype.onDragDrop = event => { forwarded.push(event); return false; };
    });
    node.onNodeCreated();
    assert.equal(node.onDragOver({dataTransfer: {types: ["Files"], files: []}}), true);
    let consumed = 0;
    assert.equal(node.onDragDrop({dataTransfer: {files: [{name: "clip.MOV"}]},
        preventDefault() { consumed++; }, stopPropagation() { consumed++; }}), true);
    assert.equal(consumed, 2);
    await new Promise(setImmediate);
    assert.equal(uploads.length, 1);
    assert.equal(node.widgets[0].value, "clip.MOV");
    for (const files of [[], [{name: "workflow.json"}], [{name: "a.mp4"}, {name: "b.mp4"}]]) {
        const event = {dataTransfer: {files},
            preventDefault() { assert.fail("unsupported drop was cancelled"); },
            stopPropagation() { assert.fail("unsupported drop was consumed"); }};
        assert.equal(node.onDragOver(event), false);
        assert.equal(node.onDragDrop(event), false);
        assert.equal(forwarded.at(-1), event);
    }
    assert.equal(uploads.length, 1);
});

test("上傳失敗不改寫已選影片，只顯示錯誤", async () => {
    const {node, elements, errors} = await fixture(500);
    node.onNodeCreated();
    node.widgets.at(-1).callback();
    const input = elements.at(-1);
    input.files = [{name: "a.mov"}];
    await input.onchange();
    assert.equal(node.widgets[0].value, "clip.mp4");
    assert.equal(errors.length, 1);
    assert.equal(node.progress, undefined);
});

test("載入工作流會記住已存的檔名並重新預覽；移除節點會釋放影片", async () => {
    const {node} = await fixture();
    node.onNodeCreated();
    node.widgets[0].value = "saved.mp4";
    assert.equal(node.onConfigure(), "configured");
    assert.ok(node.widgets[0].options.values.includes("saved.mp4"));
    const video = node.dom[0].container.children[0];
    assert.equal(video.src, "/prefix/view?filename=saved.mp4&subfolder=&type=input");
    assert.equal(node.onRemoved(), "removed");
    assert.equal(video.paused, true);
    assert.equal(video.src, undefined);
});

test("影片播放失敗只隱藏預覽，不丟錯", async () => {
    const {node} = await fixture();
    node.onNodeCreated();
    const preview = node.dom[0];
    preview.container.children[0].events.error();
    assert.equal(preview.hidden, true);
    assert.equal(preview.container.hidden, true);
});
