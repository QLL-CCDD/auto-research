"""In-memory regression cases. No live messages, receipts or scheduler writes."""
import datetime as dt
import io
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import continuity as c
import pulse

OWNERS = {k:k.lower() for k in ("CPL","DIS","PRE","DAM","BUD")}
GEN = dict(batch="b", controller="h", heartbeat="timer", lanes=OWNERS)
TIME = "2026-12-20T15:05:49+08:00"
KEY = "DAM-v424-0123456789abcdef"


def event(kind, tid="one", **data):
    return dict(event=kind, turnId=tid, controller="h", automation="timer", batch="b", **data)


def events():
    return [event("continuity_enabled"), event("heartbeat_arrived", actual=TIME),
            event("heartbeat_review", continuity={k:["v424","活动","原生与进度"] for k in OWNERS})]


class Checks(unittest.TestCase):
    def test_real_only(self):
        rows = events() + [event("manual_continuity_check","other",actual=TIME),
                           event("heartbeat_arrived","one",actual=TIME)]
        rows.append(dict(event("heartbeat_arrived","old",actual=TIME),controller="old"))
        self.assertEqual(len(c.collect(rows,GEN)),1)

    def test_gap_and_open(self):
        rows = events()[:2]
        now = dt.datetime.fromisoformat(TIME)+dt.timedelta(minutes=92)
        result = c.summary(c.collect(rows, GEN), OWNERS, now)
        self.assertIn("补核",result)
        self.assertIn("间隔异常",result)

    def test_missing_then_corrected(self):
        rows = events()
        del rows[-1]["continuity"]["DAM"]
        self.assertIn("DAM缺处置", c.issues(c.collect(rows,GEN)[0],OWNERS,[]))
        rows.append(event("continuity_correction",continuity=events()[-1]["continuity"]))
        self.assertEqual(c.issues(c.collect(rows,GEN)[0],OWNERS,[]),[])

    def test_receipt(self):
        beat = c.collect(events(), GEN)[0]
        beat["lanes"]["DAM"] = ["v424","已接",KEY+" progress"]
        rec = dict(owner="dam", code="DAM", key=KEY, time=TIME, action="accepted")
        self.assertFalse(c.issues(beat,OWNERS,[rec]))
        for changes in (dict(action="prepare"),dict(action="sent"),dict(owner="cpl"),
                        dict(time=TIME.replace("15:","14:")),dict(key=KEY+"-resume-a")):
            self.assertTrue(c.issues(beat,OWNERS,[dict(rec,**changes)]))
        self.assertIn("核实际执行",c.signals([beat],"DAM","v424"))

    def test_two_beats(self):
        rows = events()
        rows[-1]["continuity"]["BUD"] = ["v160","受阻","缺独占"]
        rows += [event("heartbeat_arrived","two",actual=TIME.replace("15:","16:")),
                 dict(rows[-1],turnId="two")]
        beats = c.collect(rows,GEN)
        self.assertIn("2拍受阻", c.signals(beats,"BUD","v160"))
        self.assertIn("2拍活动", c.signals(beats,"PRE","v424"))
        self.assertNotIn("2拍", c.signals(beats,"BUD","v161"))

    def test_marker(self):
        f = Mock()
        f.read_text.return_value = "15:00 接续｜受阻｜缺独占｜核替代和恢复条件"
        self.assertEqual(c.marker(f),"受阻")
        note = "15:00 接续｜受阻｜缺独立对象。实查替代：原批复用不增分母。依据 v1/brief.md。恢复条件为新输入获准。"
        f.read_text.return_value = note
        self.assertEqual(c.marker(f), "受阻")
        for label in ("实查替代", "依据", "恢复条件"):
            f.read_text.return_value = note.replace(label, "")
            self.assertEqual(c.marker(f), "未标")
        f.read_text.return_value = "支线结案，不表示停线"
        self.assertEqual(c.marker(f),"未标")

    def test_no_duplicate_or_unexplained_resume(self):
        with patch.object(c,"history"), patch.object(pulse,"receipts") as receipts, \
             patch.object(pulse,"B",{"state":"active","lanes":{"DAM":{"id":"dam","state":"active"}}}), \
             patch.object(pulse,"LANES",{"DAM":{"id":"dam","state":"active"}}), \
             patch.object(pulse,"running",return_value=({"DAM":[]},[])), \
             patch.object(pulse,"snapshot",return_value=(KEY,"")), patch.object(pulse,"EVENTS") as dest:
            for action in ("prepare","sent","accepted"):
                receipts.return_value = [dict(key=KEY,code="DAM",action=action)]
                with self.assertRaises(SystemExit):
                    pulse.record("prepare","DAM",KEY)
                with self.assertRaises(SystemExit):
                    pulse.record("prepare","DAM",KEY+"-resume-fake")
            dest.open.assert_not_called()


class ClosingChecks(unittest.TestCase):
    def setUp(self):
        self.now = dt.datetime.fromisoformat(TIME)
        self.beat = c.collect(events(), GEN)[0]
        self.beat["reported_at"] = TIME
        self.data = {k: ("v424", "继续", "open", "turn-" + k) for k in OWNERS}
        for k in OWNERS:
            self.beat["lanes"][k][2] = f"active@turn-{k} progress.md"

    def errors(self):
        return c.final_issues(self.beat, OWNERS, self.data, self.now)

    def test_dam_433_accepted_then_439_finished(self):
        key = "DAM-v433-01ad7f7cd49fb3f7"
        self.beat["lanes"]["DAM"] = ["v433","已接",key+" active@turn-DAM v433/progress.md"]
        rec = dict(owner="dam",code="DAM",key=key,time=TIME,action="accepted")
        self.assertFalse(c.issues(self.beat, OWNERS, [rec]))
        self.data["DAM"] = ("v439","受阻","completed","turn-DAM")
        errors = " ".join(self.errors())
        for term in ("版本已变","回合已结束","末版受阻"):
            self.assertIn(term, errors)

    def test_each_lane_with_or_without_progress(self):
        self.assertFalse(self.errors())
        for k in OWNERS:
            saved = self.data[k]
            for status in ("completed","failed","interrupted","unknown"):
                self.data[k] = ("v424","继续",status,"turn-"+k)
                self.assertTrue(self.errors())
            self.data[k] = ("v424","继续","open","different-turn")
            self.assertTrue(self.errors())
            self.data[k] = ("v424","缺进度","open","turn-"+k)
            self.assertTrue(self.errors())
            self.data[k] = saved

    def test_review_age_and_missing_time(self):
        self.now += dt.timedelta(seconds=181)
        self.assertTrue(self.errors())
        del self.beat["reported_at"]
        self.assertTrue(self.errors())

    def test_key_and_turn_without_evidence(self):
        self.beat["lanes"]["DAM"] = ["v424","已接",KEY+" active@turn-DAM"]
        self.assertIn("缺本轮实际进度依据"," ".join(self.errors()))

    def test_stop_precedes_missing_local_evidence(self):
        self.beat["lanes"]["PRE"] = ["v424","停令","用户暂停"]
        self.data["PRE"] = ("?","未知","unknown","-")
        self.assertFalse(self.errors())

    def test_block_requires_independent_check(self):
        row = self.beat["lanes"]["DAM"] = ["v424","受阻","缺输入"]
        self.data["DAM"] = ("v424","受阻","completed","turn-DAM")
        self.assertTrue(self.errors())
        row[2] = "替代=其他几何仍同源 依据=v424/progress.md 恢复=新独立试件"
        self.assertFalse(self.errors())
        self.data["DAM"] = ("v424","受阻","failed","turn-DAM")
        self.assertTrue(self.errors())
        row[1] = "待核"
        self.assertFalse(self.errors())
        row[1] = "待收"
        self.assertTrue(self.errors())
        row[2] = "原单=job-1 核登记和传回"
        self.assertFalse(self.errors())

    def test_latest_event_only(self):
        path = Mock()
        def run(*rows):
            raw = b"".join(json.dumps(dict(type="event_msg", payload=dict(
                type=kind,turn_id=str(i),error=error))).encode()+b"\n"
                for i,(kind,error) in enumerate(rows))
            path.open.return_value = io.BytesIO(raw)
            return c.lifecycle(path)
        self.assertEqual(run(("task_started",None),("task_complete",{})),("completed","1"))
        self.assertEqual(run(("task_complete",{"message":"route"}))[0],"failed")
        self.assertEqual(run(("turn_aborted",None))[0],"interrupted")
        self.assertEqual(run(("task_complete",None),("task_started",None)),("open","1"))
        path.open.return_value = io.BytesIO(b'{"type":')
        self.assertEqual(c.lifecycle(path)[0],"unknown")

    def test_numeric_latest_and_siblings(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for name in ("v99","v100","v100_retry"):
                (p/name).mkdir()
            self.assertEqual(c.latest_progress(p),("v100","缺进度"))
            for name,mark in (("v100","继续"),("v100_retry","受阻")):
                (p/name/"progress.md").write_text(f"接续｜{mark}｜原件｜下一项",encoding="utf8")
            self.assertEqual(c.latest_progress(p),("v100","分支冲突"))


if __name__ == "__main__":
    unittest.main()
