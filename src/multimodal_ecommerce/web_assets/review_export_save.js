/* One frozen review packet: fixed loopback destination, no user-supplied paths. */
(function () {
  "use strict";
  const config = JSON.parse(document.getElementById("review-export-config").textContent);
  const box = document.createElement("section");
  box.style.cssText = "padding:10px;margin:10px 0;background:#eaf5ef;border:1px solid #bdd6c7;border-radius:6px";
  const path = document.createElement("code");
  path.textContent = config.directory;
  const status = document.createElement("p");
  status.id = "export-save-status";
  status.setAttribute("role", "status");
  status.textContent = "导出 CSV 将直接保存到上方目录，无需选择位置。正在检查本地保存服务…";
  box.append(document.createTextNode("CSV 固定保存目录："), path, status);
  (document.querySelector("header") || document.body).append(box);
  window.reviewExportSave = async function (filename, rows) {
    status.textContent = "正在保存到指定 answers 文件夹…";
    try {
      const response = await fetch(config.endpoint + "/export", {
        method: "POST", redirect: "error", signal: AbortSignal.timeout(15000),
        headers: {"Content-Type": "application/json", "X-Review-Key": config.token},
        body: JSON.stringify({filename, rows})
      });
      const result = await response.json();
      if (!response.ok || result.saved !== true) throw Error(result.error || "保存校验失败");
      status.textContent = "已保存：" + result.filename + "，共 " + result.count +
        " 条答案。已保留之前保存的完整答案及较新的判断，无需移动文件。";
      if (result.preserved_newer) status.textContent += "本次有 " + result.preserved_newer + " 条旧版本提交未覆盖磁盘中的较新判断。";
      status.style.color = "#1a663e";
    } catch (error) {
      status.textContent = "未保存成功。请保留当前页面；重启“启动相关性审核自动保存.command”后重试，或下载 CSV 副本备份。";
      status.style.color = "#a12626";
      throw error;
    }
  };
  fetch(config.endpoint + "/health", {headers: {"X-Review-Key": config.token}, signal: AbortSignal.timeout(3000)})
    .then(response => {if (!response.ok) throw Error("服务校验失败"); status.textContent = "本地保存服务已连接，点击“导出”即可直接保存。";})
    .catch(() => {status.textContent = "保存服务未连接。请双击“启动相关性审核自动保存.command”；本页暂存答案不受影响。";});
}());
