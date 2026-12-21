// Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
// All Rights Reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

// Environment browser: a command builder plus searchable, filterable task cards. Layout follows the
// Isaac Lab 3 environment browser; task data comes from uw-tasks.js (window.UW_TASKS).
(function () {
  "use strict";

  const FILTERS = [["category", "Category"]];

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const child of children.flat()) {
      if (child !== undefined && child !== null) node.append(child);
    }
    return node;
  }

  // Docs root URL, derived from this script's own URL (<root>/_static/environment-browser.js); the theme's
  // data-content_root can be empty.
  const SCRIPT_URL = document.currentScript && document.currentScript.src;
  function rootPath() {
    if (SCRIPT_URL) return SCRIPT_URL.replace(/_static\/environment-browser\.js(\?.*)?$/, "");
    return document.documentElement.dataset.content_root || "";
  }

  function command(task, mode, useCheckpoint) {
    if (mode === "play") {
      const url = task.checkpoint;
      const args = [`--task ${task.id}`, "--num_envs 1"];
      // play.py downloads a checkpoint URL once and caches it
      args.push(`--checkpoint ${useCheckpoint && url ? url : "/path/to/model.pt"}`);
      if (task.playArgs) args.push(...task.playArgs);
      return `./uwlab.sh -p ${task.playScript} \\\n    ${args.join(" \\\n    ")}`;
    }
    const args = [`--task ${task.id}`, ...task.trainArgs];
    return `./uwlab.sh -p ${task.trainScript} \\\n    ${args.join(" \\\n    ")}`;
  }

  function init(container) {
    const tasks = window.UW_TASKS || [];
    const root = rootPath();
    const state = { mode: "train", task: tasks[0] && tasks[0].id, checkpoint: true, query: "", filters: {} };

    // ---- command builder ---------------------------------------------------------------
    const taskSelect = el("select", { "aria-label": "Task" });
    for (const category of [...new Set(tasks.map((t) => t.category))]) {
      const group = el("optgroup", { label: category });
      for (const task of tasks.filter((t) => t.category === category)) {
        group.append(el("option", { value: task.id, text: task.id }));
      }
      taskSelect.append(group);
    }
    const modeButtons = ["train", "play"].map((mode) =>
      el("button", { type: "button", "data-mode": mode, text: mode === "train" ? "Train" : "Play" })
    );
    const checkpointBox = el("input", { type: "checkbox", checked: true });
    const checkpointLabel = el("label", { class: "uw-env-checkpoint" }, checkpointBox,
      el("span", { text: "Use the published checkpoint" }));
    const code = el("code");
    const copyButton = el("button", { type: "button", class: "uw-env-copy", text: "Copy" });
    const note = el("p", { class: "uw-env-note", role: "status" });
    const builder = el("section", { class: "uw-env-builder", "aria-label": "Command builder" },
      el("div", { class: "uw-env-builder-row" },
        el("div", { class: "uw-env-mode", role: "group", "aria-label": "Command mode" }, modeButtons),
        el("label", { class: "uw-env-task" }, el("span", { text: "--task" }), taskSelect),
        checkpointLabel),
      el("div", { class: "uw-env-command" }, el("pre", {}, code), copyButton),
      note);

    // ---- search and filters ------------------------------------------------------------
    const search = el("input", { type: "search", class: "uw-env-search", placeholder: "Search tasks, robots, IDs…",
      "aria-label": "Search tasks" });
    const chipRows = FILTERS.map(([key, label]) => {
      const values = [...new Set(tasks.map((t) => t[key]).filter(Boolean))];
      const chips = values.map((value) =>
        el("button", { type: "button", class: "uw-env-chip", "data-key": key, "data-value": value, text: value }));
      return el("div", { class: "uw-env-chip-row" }, el("span", { class: "uw-env-chip-label", text: label }), chips);
    });
    const count = el("p", { class: "uw-env-count", "aria-live": "polite" });
    const grid = el("div", { class: "uw-env-grid" });
    container.append(builder, el("section", { class: "uw-env-catalog", "aria-label": "Task catalog" },
      search, chipRows, count, grid));

    // ---- cards -------------------------------------------------------------------------
    const cards = tasks.map((task) => {
      const badges = [task.physics].filter(Boolean)
        .map((b) => el("span", { class: "uw-env-badge", text: b }));
      const links = [];
      if (task.doc) links.push(el("a", { href: root + task.doc, text: "Guide" }));
      if (task.checkpoint) links.push(el("a", { href: task.checkpoint, text: "Expert checkpoint" }));
      const card = el("article", { class: "uw-env-card", tabindex: "0", "data-id": task.id },
        el("img", { src: root + task.image, alt: task.name, loading: "lazy" }),
        el("div", { class: "uw-env-card-body" },
          el("p", { class: "uw-env-card-group", text: `${task.group} · ${task.robot}` }),
          el("h3", { text: task.name }),
          el("code", { class: "uw-env-card-id", text: task.id }),
          el("p", { text: task.desc }),
          el("div", { class: "uw-env-badges" }, badges),
          links.length ? el("div", { class: "uw-env-links" }, links) : null));
      card.addEventListener("click", (event) => {
        if (event.target.closest("a")) return;
        state.task = task.id;
        render();
        builder.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
      card.addEventListener("keydown", (event) => {
        if (event.key === "Enter") card.click();
      });
      return [task, card];
    });

    function matches(task) {
      for (const [key, values] of Object.entries(state.filters)) {
        if (values.size && !values.has(task[key])) return false;
      }
      if (!state.query) return true;
      const text = [task.id, task.name, task.desc, task.group, task.robot, task.physics, task.policy].join(" ").toLowerCase();
      return state.query.split(/\s+/).every((word) => text.includes(word));
    }

    function render() {
      const task = tasks.find((t) => t.id === state.task) || tasks[0];
      taskSelect.value = task.id;
      for (const button of modeButtons) {
        const active = button.dataset.mode === state.mode;
        button.classList.toggle("is-active", active);
        button.setAttribute("aria-pressed", String(active));
      }
      const canDownload = state.mode === "play" && Boolean(task.checkpoint);
      checkpointLabel.hidden = !canDownload;
      checkpointBox.checked = state.checkpoint;
      code.textContent = command(task, state.mode, state.checkpoint);
      if (state.mode === "train" && task.trainScript.startsWith("scripts_v2")) {
        note.textContent = "SGS tasks train with their own entry point; add --reset_bank to reuse a collected bank.";
      } else {
        note.textContent = "";
      }
      note.hidden = !note.textContent;
      let shown = 0;
      for (const [t, card] of cards) {
        const visible = matches(t);
        card.hidden = !visible;
        card.classList.toggle("is-selected", t.id === task.id);
        if (visible) shown += 1;
      }
      count.textContent = `${shown} of ${tasks.length} tasks`;
      for (const row of chipRows) {
        for (const chip of row.querySelectorAll(".uw-env-chip")) {
          const set = state.filters[chip.dataset.key];
          const on = Boolean(set && set.has(chip.dataset.value));
          chip.classList.toggle("is-active", on);
          chip.setAttribute("aria-pressed", String(on));
        }
      }
    }

    for (const button of modeButtons) {
      button.addEventListener("click", () => { state.mode = button.dataset.mode; render(); });
    }
    taskSelect.addEventListener("change", () => { state.task = taskSelect.value; render(); });
    checkpointBox.addEventListener("change", () => { state.checkpoint = checkpointBox.checked; render(); });
    search.addEventListener("input", () => { state.query = search.value.trim().toLowerCase(); render(); });
    for (const row of chipRows) {
      row.addEventListener("click", (event) => {
        const chip = event.target.closest(".uw-env-chip");
        if (!chip) return;
        const set = (state.filters[chip.dataset.key] ||= new Set());
        if (set.has(chip.dataset.value)) set.delete(chip.dataset.value); else set.add(chip.dataset.value);
        render();
      });
    }
    copyButton.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(code.textContent);
        copyButton.textContent = "Copied";
      } catch (error) {
        copyButton.textContent = "Select and copy";
      }
      setTimeout(() => { copyButton.textContent = "Copy"; }, 1500);
    });
    for (const card of grid.children) card.remove();
    grid.append(...cards.map(([, card]) => card));
    render();
  }

  function boot() {
    document.querySelectorAll("[data-uw-environment-browser]").forEach(init);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
