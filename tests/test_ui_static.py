"""Static safety and four-view flow checks for the UI (units 39-40)."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")


def _function_body(name):
    match = re.search(
        r"(?:async\s+)?function\s+" + re.escape(name) + r"\([^)]*\)\s*\{(.*?)\n\}",
        HTML,
        re.S,
    )
    if not match:
        raise AssertionError(f"function {name} not found")
    return match.group(1)


class TestUIFourViews(unittest.TestCase):
    def test_four_views_have_titles_tabs_and_switch_entries(self):
        for name, title in (
            ("identity", "身份"),
            ("publish", "发布"),
            ("recommend", "推荐"),
            ("audit", "审核记录"),
        ):
            self.assertIn(f'id="view-{name}"', HTML)
            self.assertIn(f'data-view="{name}"', HTML)
            self.assertIn(f'<h2>{title}</h2>', HTML)
            self.assertIn(f'data-view-button="{name}"', HTML)
        self.assertEqual(HTML.count('data-view-button="'), 4)
        self.assertEqual(HTML.count('class="view-actions"'), 4)
        self.assertIn("function showView", HTML)
        self.assertGreaterEqual(HTML.count("onclick=\"showView("), 4)

    def test_view_switch_only_changes_display_state(self):
        body = _function_body("showView")
        self.assertNotIn("fetch", body)
        self.assertNotIn("api(", body)
        self.assertNotIn("loadAudit", body)
        self.assertNotIn("rec(", body)
        self.assertIn("view.hidden", body)
        self.assertIn("data-view-button", body)

    def test_no_alert_or_dynamic_innerhtml(self):
        self.assertNotIn("innerHTML", HTML)
        self.assertNotIn("insertAdjacentHTML", HTML)
        self.assertNotIn("alert(", HTML)
        self.assertIn("[hidden]{display:none !important}", HTML)


class TestUIStatesAndPermissions(unittest.TestCase):
    def test_loading_empty_error_and_permission_markers(self):
        for token in (
            "加载中…",
            "登录中…",
            "发布中…",
            "刷新中…",
            "暂无审核记录",
            "暂无推荐",
            "请输入要发布的内容",
            "请输入用户编号",
            "请先登录",
            "网络错误",
            "用户不存在",
            "请求参数错误",
            "请求失败",
            "登录失败",
            "发布失败",
            "推荐加载失败",
            "审核记录加载失败",
            "loginStatus",
            "publishStatus",
            "recState",
            "auditState",
            "publishPermission",
            "recPermission",
        ):
            self.assertIn(token, HTML)

    def test_permission_is_frontend_only_and_restores_after_login(self):
        self.assertIn("仅前端流程提示，非服务端鉴权", HTML)
        self.assertIn("currentUser", HTML)
        self.assertIn("function updateControls", HTML)
        self.assertIn("$('#loginBtn').disabled=busy.login", HTML)
        self.assertIn("$('#publishBtn').disabled=busy.publish||!logged", HTML)
        self.assertIn("$('#recBtn').disabled=busy.recommend||!logged", HTML)
        self.assertIn("$('#auditRefreshBtn').disabled=busy.audit", HTML)
        self.assertIn("$('#publishForm').hidden=!logged", HTML)
        self.assertIn("$('#publishPermission').hidden=logged", HTML)
        self.assertIn("$('#recForm').hidden=!logged", HTML)
        self.assertIn("$('#recPermission').hidden=logged", HTML)

    def test_empty_audit_hides_table_instead_of_blank_rows(self):
        self.assertIn("暂无审核记录", HTML)
        self.assertIn("$('#auditTable').hidden=true", HTML)
        self.assertIn("$('#auditTable').hidden=false", HTML)
        self.assertIn("setState($('#auditState'),'')", HTML)

    def test_errors_use_readable_text_not_html_or_alert(self):
        body = _function_body("formatError")
        for token in ("用户不存在", "请求参数错误", "请求失败", "网络错误"):
            self.assertIn(token, body)
        self.assertIn("setState($('#loginStatus'),'登录失败：'", HTML)
        self.assertIn("setState($('#publishStatus'),'发布失败：'", HTML)
        self.assertIn("setState($('#recState'),'推荐加载失败：'", HTML)
        self.assertIn("setState($('#auditState'),'审核记录加载失败：'", HTML)


class TestUIFlowAndSafety(unittest.TestCase):
    def test_publish_refreshes_audit_and_marks_new_record_visible(self):
        body = _function_body("publish")
        self.assertIn("await loadAudit()", body)
        self.assertIn("审核记录已刷新", body)
        self.assertIn("审核记录刷新失败", body)
        self.assertIn("publishAuditBtn", body)
        self.assertIn("$('#txt').value=''", body)
        self.assertIn("失败时保留输入", HTML)
        self.assertIn("auditCount", HTML)

    def test_recommendation_keeps_reason_item_id_and_empty_state(self):
        self.assertIn("推荐理由：", HTML)
        self.assertIn("item.item_id", HTML)
        self.assertIn("暂无推荐", HTML)
        body = _function_body("rec")
        self.assertIn("await api('/api/recommend", body)
        self.assertIn("setState($('#recState'),'加载中…','loading')", body)
        self.assertIn("推荐加载失败：", body)

    def test_audit_evidence_source_and_degraded_metadata_are_preserved(self):
        for token in (
            "textContent",
            "replaceChildren",
            "createElement",
            "evidence_span",
            "sourceNode",
            "degradedNode",
            "已降级",
            "正常",
            "证据：空",
            "span [",
            "mark",
        ):
            self.assertIn(token, HTML)
        self.assertIn("evidenceNode(x.text,x)", HTML)
        self.assertIn("sourceNode(x)", HTML)
        self.assertIn("degradedNode(x)", HTML)

    def test_existing_api_endpoints_are_used(self):
        for endpoint in (
            "/api/login",
            "/api/publish",
            "/api/recommend?user_id=",
            "/api/audit?limit=15",
            "/api/stats",
        ):
            self.assertIn(endpoint, HTML)

    def test_login_preserves_input_and_shows_current_user(self):
        self.assertIn("$('#uid').value.trim()", HTML)
        self.assertIn("当前：", HTML)
        self.assertIn("$('#currentBadge').textContent=r.name", HTML)
        self.assertIn("登录成功；现在可以进入发布或推荐。", HTML)

    def test_no_backend_auth_claim(self):
        self.assertIn("非服务端鉴权", HTML)
        self.assertNotIn("服务端已鉴权", HTML)
        self.assertNotIn("服务端已完成权限控制", HTML)


if __name__ == "__main__":
    unittest.main()
