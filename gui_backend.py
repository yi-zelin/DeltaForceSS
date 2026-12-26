"""State and worker for the local desktop frontend."""
import copy
import json
import logging
import os
import time
from pathlib import Path
from threading import Condition, Event, Thread

import main as game


DEPARTMENTS = ('tech', 'work', 'medical', 'armor')
PROJECT = Path(__file__).resolve().parent
SETTINGS_FILE = PROJECT / '.deltaforce-gui.json'
trace = logging.getLogger('deltaforce.trace')


class Stopped(Exception):
    pass


class OcrUnavailable(Exception):
    pass


class Controller:
    track_started_orders = True

    def __init__(self, path=SETTINGS_FILE):
        self.path = path
        self.catalog = {
            dep: {item: category for category, names in game.config['departments'][dep].items() for item in names}
            for dep in DEPARTMENTS
        }
        self.changed = Condition()
        self.cancel = Event()
        self.worker = None
        self.running = False
        self.error = None
        self.revision = 0
        self.plan_versions = dict.fromkeys(DEPARTMENTS, 0)
        self.jobs = {}
        self.first_scan = True
        self.collect_only = set()
        self.queue_history = {dep: [] for dep in DEPARTMENTS}
        self.rescan_requested = False
        self.settings = {key: game.user_config[key] for key in ('TESSERACT_PATH', 'background_mode', 'debug_mode')}
        self.plans = {}
        self.observations = {}
        self.produced = {dep: {} for dep in DEPARTMENTS}
        for dep in DEPARTMENTS:
            self.plans[dep] = {
                'enabled': True, 'mode': 'loop', 'selected': None, 'nextItem': None,
                'queue': [], 'quantityDone': 0,
            }
            self.observations[dep] = {'status': 'unknown', 'currentItem': None, 'endsAt': None}
        if path.is_file():
            saved = json.loads(path.read_text(encoding='utf-8'))
            for dep in DEPARTMENTS:
                # Loop selections belong to this session, including when switching modes.
                self.plans[dep] = self.validate_plan(dep, {
                    **saved['plans'][dep], 'selected': None, 'nextItem': None,
                })
                self.plans[dep]['queueFinished'] = saved['plans'][dep].get('queueFinished') is True
                # A saved queue is a draft, never an instruction to start on launch.
                if self.plans[dep]['mode'] == 'queue' and self.plans[dep]['queue']:
                    self.plans[dep]['enabled'] = False
            self.settings.update(saved['settings'])
            self.queue_history.update(saved.get('queueHistory', {}))

    def notify(self):
        self.revision += 1
        self.changed.notify_all()

    def persist(self):
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps({'plans': self.plans, 'settings': self.settings, 'queueHistory': self.queue_history}, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(temporary, self.path)

    def target(self, dep):
        return self.plan_target(self.plans[dep])

    @staticmethod
    def plan_target(plan):
        if not plan['enabled']:
            return None
        if plan['mode'] == 'loop':
            return plan['nextItem'] or plan['selected']
        return plan['queue'][0]['name'] if plan['queue'] else None

    def priority(self, dep):
        if not self.plans[dep]['enabled']:
            return float('inf')
        observation = self.observations[dep]
        if observation['status'] == 'complete' or (observation['status'] == 'idle' and self.target(dep)):
            return 0
        deadline = observation['endsAt']
        return max(0, deadline - time.time()) if deadline is not None else float('inf')

    def snapshot(self):
        with self.changed:
            candidate = min(DEPARTMENTS, key=self.priority)
            return copy.deepcopy({
                'revision': self.revision, 'running': self.running and not self.cancel.is_set(),
                'stopping': self.running and self.cancel.is_set(), 'error': self.error,
                'settings': self.settings,
                'nextDepartment': candidate if self.priority(candidate) < float('inf') else None,
                'stations': {
                    dep: {
                        **self.plans[dep], **self.observations[dep],
                        'options': list(self.catalog[dep]), 'produced': self.produced[dep],
                        'planVersion': self.plan_versions[dep],
                        'queueHistory': self.queue_history[dep],
                        'activeQueueIndex': self.jobs.get(dep, {}).get('queueIndex'),
                        'activeQueueUnit': self.jobs.get(dep, {}).get('queueUnit'),
                        'pending': self.observations[dep]['status'] == 'idle' and self.target(dep) is not None,
                    } for dep in DEPARTMENTS
                },
            })

    def validate_plan(self, dep, plan):
        allowed = self.catalog[dep]
        if type(plan.get('enabled')) is not bool or plan.get('mode') not in ('loop', 'queue'):
            raise ValueError('制造模式无效。')
        for key in ('selected', 'nextItem'):
            if plan.get(key) is not None and plan[key] not in allowed:
                raise ValueError('物品不属于这个部门。')
        queue = plan.get('queue')
        if not isinstance(queue, list) or len(queue) > 1000:
            raise ValueError('制造队列无效。')
        for entry in queue:
            if entry['name'] not in allowed or type(entry['quantity']) is not int or not 1 <= entry['quantity'] <= 999:
                raise ValueError('队列物品或数量无效。')
        done = plan.get('quantityDone', 0)
        if type(done) is not int or not 0 <= done < (queue[0]['quantity'] if queue else 1):
            raise ValueError('队列进度无效。')
        return {
            **{key: plan.get(key) for key in ('enabled', 'mode', 'selected', 'nextItem')},
            'queue': [{'name': row['name'], 'quantity': row['quantity']} for row in queue],
            'quantityDone': done,
        }

    def command(self, body):
        with self.changed:
            action = body.get('action')
            trace.info('Command: %s', action)
            if action == 'start':
                if not self.running:
                    self.cancel.clear()
                    self.first_scan = True
                    self.collect_only.clear()
                    self.rescan_requested = False
                    self.error = None
                    self.running = True
                    self.produced = {dep: {} for dep in DEPARTMENTS}
                    self.worker = Thread(target=self.run, daemon=True)
                    self.worker.start()
            elif action == 'stop':
                self.cancel.set()
            elif action == 'dismiss':
                self.error = None
            elif action == 'plan':
                dep = body['department']
                if dep not in self.plans:
                    raise ValueError('部门无效。')
                if body.get('version') != self.plan_versions[dep]:
                    raise ValueError('队列刚刚更新，请重新操作。')
                old = self.plans[dep]
                plan = self.validate_plan(dep, body['plan'])
                finished = old.get('queueFinished', False)
                replay = body.get('restartQueue') is True and plan['mode'] == 'queue' and plan['enabled']
                resumes = finished and plan['mode'] == 'queue' and bool(plan['queue'])
                if resumes:
                    plan['enabled'] = True
                plan['queueFinished'] = finished and plan['mode'] == 'queue' and not plan['queue'] and not plan['enabled']
                if old != plan:
                    mode_changed = (old['enabled'], old['mode']) != (plan['enabled'], plan['mode'])
                    adding_to_idle = (
                        self.observations[dep]['status'] in ('idle', 'unknown')
                        and self.plan_target(old) is None
                        and self.plan_target(plan) is not None
                    )
                    clearing_loop = (
                        old['mode'] == 'loop' and self.plan_target(old) is not None
                        and self.plan_target(plan) is None
                    )
                    if self.running and (mode_changed or adding_to_idle or clearing_loop):
                        self.cancel.set()
                        self.notify()
                    self.plans[dep] = plan
                    history = self.queue_history[dep]
                    if replay or plan['mode'] != old['mode']:
                        self.queue_history[dep] = []
                    elif not finished and not old['enabled'] and not old['queue'] and plan['enabled']:
                        self.queue_history[dep] = []
                    try:
                        self.persist()
                    except OSError:
                        self.plans[dep] = old
                        self.queue_history[dep] = history
                        raise
                    self.plan_versions[dep] += 1
                    job = self.jobs.get(dep)
                    if (job and job.get('version') == self.plan_versions[dep] - 1
                            and not replay and old['mode'] == plan['mode'] == 'queue'
                            and old['queue'] and plan['queue']
                            and old['queue'][0]['name'] == plan['queue'][0]['name']
                            and old['quantityDone'] == plan['quantityDone']):
                        job['version'] = self.plan_versions[dep]
                    self.rescan_requested = True
            elif action == 'settings':
                key, value = body['key'], body['value']
                expected = {'TESSERACT_PATH': str, 'background_mode': bool, 'debug_mode': bool}
                if key not in expected or type(value) is not expected[key]:
                    raise ValueError('高级设置无效。')
                old = self.settings[key]
                self.settings[key] = value
                try:
                    self.persist()
                except OSError:
                    self.settings[key] = old
                    raise
                if value != old:
                    self.rescan_requested = True
            else:
                raise ValueError('未知操作。')
            self.notify()
            return self.snapshot()

    def check_cancelled(self):
        if self.cancel.is_set():
            raise Stopped()

    def configure_ocr(self, settings):
        executable = Path(settings['TESSERACT_PATH'])
        if not executable.is_absolute():
            executable = PROJECT / executable
        if not executable.is_file():
            raise OcrUnavailable('请在高级设置中选择有效的 OCR 程序路径。')
        game.pytesseract.pytesseract.tesseract_cmd = str(executable)
        game.debug_mode = settings['debug_mode']

    def refresh(self):
        # Controller plans are already synchronized under self.changed.
        pass

    def enabled(self, dep):
        with self.changed:
            return self.plans[dep]['enabled']

    def order_for(self, dep):
        with self.changed:
            if dep in self.collect_only:
                return None
            target = self.target(dep)
            if target is None:
                return None
            return self.catalog[dep][target], target, self.plan_versions[dep]

    def before_start(self, dep):
        # The desktop queue is consumed when completion is observed.
        pass

    def on_started(self, dep, order, confirmed):
        if not confirmed:
            return
        _, item, version = order
        with self.changed:
            plan = self.plans[dep]
            job = {'item': item, 'version': version, 'counted': False}
            if version == self.plan_versions[dep]:
                if plan['mode'] == 'queue' and plan['queue'] and plan['queue'][0]['name'] == item:
                    job['queueIndex'] = len(self.queue_history[dep])
                    job['queueUnit'] = plan['quantityDone'] + 1
                if plan['mode'] == 'loop' and plan['nextItem'] == item:
                    before = plan.copy()
                    plan.update(selected=item, nextItem=None)
                    try:
                        self.persist()
                    except OSError:
                        self.plans[dep] = before
                        raise
                    self.plan_versions[dep] += 1
            self.jobs[dep] = job

    def on_scan(self, readings):
        with self.changed:
            # Let the post-collection scan confirm idle before scheduling another item.
            self.collect_only = {dep for dep, value in readings.items()
                                 if self.first_scan and value == -1}
            self.first_scan = False
            for dep, value in readings.items():
                job = self.jobs.get(dep)
                if value == -2:
                    status = 'idle'
                    self.jobs.pop(dep, None)
                elif value == -1:
                    status = 'complete'
                    if job and not job['counted']:
                        self.record_completion(dep, job)
                elif value is None:
                    status = self.observations[dep]['status']
                else:
                    status = 'making'
                self.observations[dep] = {
                    'status': status,
                    'currentItem': job['item'] if job and status != 'idle' else None,
                    'endsAt': time.time() + value if value is not None and value >= 0 else None,
                }
            self.notify()

    def record_completion(self, dep, job):
        item = job['item']
        plan = self.plans[dep]
        if (job['version'] == self.plan_versions[dep] and plan['mode'] == 'queue'
                and plan['queue'] and plan['queue'][0]['name'] == item):
            before = copy.deepcopy(plan)
            history = self.queue_history[dep]
            history_length = len(history)
            plan['quantityDone'] += 1
            if plan['quantityDone'] >= plan['queue'][0]['quantity']:
                history.append(plan['queue'].pop(0))
                plan['quantityDone'] = 0
            if not plan['queue']:
                plan.update(enabled=False, queueFinished=True)
            try:
                self.persist()
            except OSError:
                self.plans[dep] = before
                del history[history_length:]
                raise
            self.plan_versions[dep] += 1
        self.produced[dep][item] = self.produced[dep].get(item, 0) + 1
        job['counted'] = True

    def wait_for_next_round(self, seconds):
        with self.changed:
            self.changed.wait_for(
                lambda: self.cancel.is_set() or self.rescan_requested,
                timeout=seconds,
            )
            self.rescan_requested = False

    def run(self):
        failure = None
        try:
            game.operation_context.cancel = self.cancel
            game.operation_context.guard = self.check_cancelled
            game.operation_context.trace = trace.info
            trace.info('Starting integrated manufacturing worker')
            while not self.cancel.is_set():
                with self.changed:
                    settings = self.settings.copy()
                hwnd = game.win32gui.FindWindow('UnrealWindow', '三角洲行动  ')
                trace.info('Round start: game window=%s', hwnd)
                delay = game.run_manufacturing_round(
                    hwnd, settings['background_mode'], self,
                    prepare=lambda: self.configure_ocr(settings),
                )
                trace.info('Waiting up to %.1fs for the next round', delay)
                self.wait_for_next_round(delay)
        except Stopped:
            pass
        except game.IncorrectResolution as exc:
            failure = {'reason': 'resolution', 'detail': str(exc)}
        except game.IncorrectPageError as exc:
            failure = {'reason': 'page', 'detail': str(exc)}
        except (OcrUnavailable, game.pytesseract.TesseractError, game.pytesseract.TesseractNotFoundError) as exc:
            failure = {'reason': 'ocr', 'detail': str(exc)}
        except Exception as exc:
            trace.exception('Manufacturing worker error')
            failure = {'reason': 'runtime', 'detail': str(exc)}
        finally:
            with self.changed:
                self.running = False
                self.error = failure if not self.cancel.is_set() else None
                trace.info('Manufacturing worker stopped: %s', self.error or 'requested stop')
                self.notify()
