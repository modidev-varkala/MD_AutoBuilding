import os

import numpy as np

from qgis.PyQt.QtCore import Qt, QSize
from qgis.PyQt.QtGui import QIcon, QColor, QImage, QKeySequence
from qgis.PyQt.QtWidgets import (
    QAction, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QSpinBox, QVBoxLayout
)
from qgis.core import (
    Qgis, QgsWkbTypes, QgsPointXY, QgsGeometry, QgsFeature, QgsRectangle,
    QgsCoordinateTransform, QgsProject, QgsVectorLayer, QgsRasterLayer,
    QgsMapSettings, QgsMapRendererSequentialJob, QgsSettings
)
from qgis.gui import QgsMapTool, QgsRubberBand

from .outline import extract_outline, OutlineError

DEFAULT_SHORTCUT = 'Ctrl+Alt+A'
S = 'MD_AutoBuilding/'


def get_cfg():
    s = QgsSettings()
    return {
        'tolerance': int(s.value(S + 'tolerance', 30)),
        'min_edge': int(s.value(S + 'min_edge', 6)),
        'window': int(s.value(S + 'window', 800)),
        'auto': str(s.value(S + 'auto', 'true')).lower() in ('1', 'true', 'yes'),
        'mode': str(s.value(S + 'mode', 'two')),   # 'two' = 2 wall corners then auto, 'one' = single click
    }


def set_cfg(key, value):
    if isinstance(value, str):
        QgsSettings().setValue(S + key, value)
    else:
        QgsSettings().setValue(S + key, value if isinstance(value, bool) else int(value))


class AutoBuildingTool(QgsMapTool):
    def __init__(self, iface, finished_callback):
        super().__init__(iface.mapCanvas())
        self.iface = iface
        self.canvas = iface.mapCanvas()
        self.finished_callback = finished_callback
        self.last = None  # (layer, fid) of last saved building, for undo
        self.pts = []     # corners of the wall picked so far (map coordinates)
        self.last_wall = None  # (p1, p2, flip) of the last two-point capture, for the F key
        self.rb = QgsRubberBand(self.canvas, QgsWkbTypes.LineGeometry)
        self.rb.setColor(QColor(255, 0, 0))
        self.rb.setWidth(2)
        self.setCursor(Qt.CrossCursor)

    # ------------------------------------------------------------- helpers
    def _msg(self, text, level=Qgis.Warning, secs=4):
        self.iface.messageBar().pushMessage('MD_AutoBuilding', text, level, secs)

    def _render(self, center, n):
        mupp = self.canvas.mapUnitsPerPixel()
        half = n * mupp / 2.0
        ext = QgsRectangle(center.x() - half, center.y() - half, center.x() + half, center.y() + half)
        layers = [l for l in self.canvas.layers() if isinstance(l, QgsRasterLayer)]
        if not layers:
            return None, None, None
        ms = QgsMapSettings()
        ms.setDestinationCrs(self.canvas.mapSettings().destinationCrs())
        ms.setTransformContext(QgsProject.instance().transformContext())
        ms.setLayers(layers)
        ms.setExtent(ext)
        ms.setOutputSize(QSize(n, n))
        ms.setBackgroundColor(QColor(255, 255, 255))
        job = QgsMapRendererSequentialJob(ms)
        job.start()
        job.waitForFinished()
        img = job.renderedImage().convertToFormat(QImage.Format_RGB32)
        ptr = img.constBits()
        ptr.setsize(img.sizeInBytes())
        arr = np.frombuffer(ptr, np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)
        return arr[:img.height(), :img.width(), :3].copy(), ext, mupp

    # --------------------------------------------------------------- events
    def _reset_pick(self):
        self.pts = []
        self.rb.reset(QgsWkbTypes.LineGeometry)

    def canvasMoveEvent(self, event):
        if len(self.pts) == 1:
            self.rb.reset(QgsWkbTypes.LineGeometry)
            self.rb.addPoint(self.pts[0], False)
            self.rb.addPoint(self.toMapCoordinates(event.pos()), True)

    def canvasReleaseEvent(self, event):
        if event.button() == Qt.RightButton and self.pts:
            self._reset_pick()
            return
        if event.button() != Qt.LeftButton:
            return
        click = self.toMapCoordinates(event.pos())
        if get_cfg()['mode'] == 'one':
            self._capture(click, None)
            return
        # two-point mode: two corners of ONE wall, then the rest is captured automatically
        self.pts.append(click)
        if len(self.pts) == 1:
            self._msg('Now click the second corner of the same wall.', Qgis.Info, 4)
            return
        p1, p2 = self.pts
        self._reset_pick()
        self.last_wall = (p1, p2, False)
        self._capture(None, (p1, p2), False)

    def _capture(self, click, wall, flip=False):
        """click: map point (one-click mode) or wall: (p1, p2) map points (two-point mode)."""
        cfg = get_cfg()
        centre = click if wall is None else QgsPointXY(
            (wall[0].x() + wall[1].x()) / 2.0, (wall[0].y() + wall[1].y()) / 2.0)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            res, ext, mupp, last_err = None, None, None, None
            # If the building does not fit the capture window, retry once with a bigger one.
            for n in (cfg['window'], min(1600, int(cfg['window'] * 1.6))):
                rgb, ext, mupp = self._render(centre, n)
                if rgb is None:
                    self._msg('No visible raster/imagery layer. Add or turn on your aerial image.')
                    return
                base = None
                if wall is not None:
                    base = tuple(((p.x() - ext.xMinimum()) / mupp, (ext.yMaximum() - p.y()) / mupp)
                                 for p in wall)
                try:
                    res = extract_outline(rgb, (n // 2, n // 2), cfg['tolerance'], cfg['min_edge'],
                                          cfg['auto'], base, flip)
                    break
                except OutlineError as e:
                    last_err, res = e, None
                    if n >= 1600:
                        break
            if res is None:
                self._msg(str(last_err))
                return

            def to_map(pt):
                return QgsPointXY(ext.xMinimum() + pt[0] * mupp, ext.yMaximum() - pt[1] * mupp)

            geom = None
            for key in ('poly', 'rect'):
                pts = res.get(key)
                if not pts:
                    continue
                ring = [to_map(p) for p in pts]
                g = QgsGeometry.fromPolygonXY([ring + [ring[0]]])
                if not g.isEmpty() and g.area() > 0 and g.isGeosValid():
                    geom = g
                    break
            if geom is None:
                self._msg('Could not build a valid outline here. Try adjusting the tolerance (+ / -).')
                return
            if self._save_geometry(geom) and wall is not None:
                self._msg('Captured. Wrong side of the wall? Press F to flip, Backspace to undo.',
                          Qgis.Info, 5)
        finally:
            QApplication.restoreOverrideCursor()

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key_Escape:
            event.accept()
            if self.pts:
                self._reset_pick()
            else:
                self.finished_callback(self)
        elif key in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus, Qt.Key_Underscore):
            event.accept()
            step = 5 if key in (Qt.Key_Plus, Qt.Key_Equal) else -5
            tol = max(5, min(120, get_cfg()['tolerance'] + step))
            set_cfg('tolerance', tol)
            self._msg('Colour tolerance: %d' % tol, Qgis.Info, 2)
        elif key == Qt.Key_F:
            event.accept()
            if not self.last_wall or not self.last:
                self._msg('Nothing to flip. Pick a wall first.', Qgis.Info, 2)
                return
            p1, p2, flip = self.last_wall
            self._undo(quiet=True)
            self.last_wall = (p1, p2, not flip)
            self._capture(None, (p1, p2), not flip)
        elif key in (Qt.Key_Backspace, Qt.Key_Delete) or (
                key == Qt.Key_Z and event.modifiers() & Qt.ControlModifier):
            event.accept()
            if self.pts:
                self._reset_pick()
            else:
                self._undo()
        else:
            event.ignore()

    def deactivate(self):
        self._reset_pick()
        super().deactivate()

    # ---------------------------------------------------------------- saving
    def _save_geometry(self, map_geom):
        layer = self.iface.activeLayer()
        if not isinstance(layer, QgsVectorLayer) or not layer.isValid():
            self._msg('Select your existing polygon layer first.')
            return False
        if QgsWkbTypes.geometryType(layer.wkbType()) != QgsWkbTypes.PolygonGeometry:
            self._msg('The active layer is not a polygon layer. Select your building polygon layer.')
            return False
        project_crs = self.canvas.mapSettings().destinationCrs()
        geom = QgsGeometry(map_geom)
        if project_crs != layer.crs():
            tr = QgsCoordinateTransform(project_crs, layer.crs(), QgsProject.instance())
            if geom.transform(tr) != Qgis.GeometryOperationResult.Success:
                self._msg('Could not transform the outline to the active layer CRS.')
                return False
        started_here = False
        if not layer.isEditable():
            if not layer.startEditing():
                self._msg('Could not start editing the active layer.')
                return False
            started_here = True
        feat = QgsFeature(layer.fields())
        feat.setGeometry(geom)
        if not layer.addFeature(feat):
            if started_here:
                layer.rollBack()
            self._msg('Could not add the building to the active layer.')
            return False
        fid = feat.id()
        if started_here:
            if not layer.commitChanges():
                layer.rollBack()
                self._msg('Could not save changes: ' + '; '.join(layer.commitErrors()))
                return False
            ids = layer.allFeatureIds()
            fid = max(ids) if ids else fid
        layer.updateExtents()
        layer.selectByIds([fid])
        self.iface.setActiveLayer(layer)
        self.last = (layer, fid)
        self.canvas.refresh()
        return True

    def _undo(self, quiet=False):
        if not self.last:
            if not quiet:
                self._msg('Nothing to undo.', Qgis.Info, 2)
            return
        layer, fid = self.last
        self.last = None
        try:
            was_editable = layer.isEditable()
            if not was_editable:
                layer.startEditing()
            layer.deleteFeature(fid)
            if not was_editable:
                layer.commitChanges()
            layer.triggerRepaint()
            if not quiet:
                self._msg('Last building removed.', Qgis.Info, 2)
        except Exception as e:  # layer may have been removed
            self._msg('Undo failed: %s' % e)


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('MD_AutoBuilding settings')
        cfg = get_cfg()
        form = QFormLayout()
        self.tol = QSpinBox(); self.tol.setRange(5, 120); self.tol.setValue(cfg['tolerance'])
        self.tol.setToolTip('Higher = selects more colour variation (e.g. textured roofs).')
        self.edge = QSpinBox(); self.edge.setRange(1, 50); self.edge.setValue(cfg['min_edge'])
        self.edge.setToolTip('Steps shorter than this (screen pixels) are straightened out.')
        self.win = QSpinBox(); self.win.setRange(300, 1600); self.win.setSingleStep(50); self.win.setValue(cfg['window'])
        self.win.setToolTip('Size of the area analysed around the click. Retries automatically with a larger area if the building does not fit.')
        self.auto = QCheckBox('Auto-expand tolerance (captures shaded/sunlit roof parts)')
        self.auto.setChecked(cfg['auto'])
        self.auto.setToolTip('Raises the tolerance step by step and keeps the largest result '
                             'that does not leak onto the ground or neighbours.')
        self.mode = QComboBox()
        self.mode.addItem('2 corners of one wall, then auto capture', 'two')
        self.mode.addItem('Single click inside the building', 'one')
        self.mode.setCurrentIndex(0 if cfg['mode'] == 'two' else 1)
        self.mode.setToolTip('Two-point mode fixes the exact building direction and first wall.')
        form.addRow('Capture mode', self.mode)
        form.addRow('Colour tolerance', self.tol)
        form.addRow('', self.auto)
        form.addRow('Smoothing: min edge (px)', self.edge)
        form.addRow('Capture window (px)', self.win)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(box)

    def save(self):
        set_cfg('tolerance', self.tol.value())
        set_cfg('min_edge', self.edge.value())
        set_cfg('window', self.win.value())
        set_cfg('auto', self.auto.isChecked())
        set_cfg('mode', self.mode.currentData())


class MD_AutoBuilding:
    def __init__(self, iface):
        self.iface = iface
        self.action = None
        self.settings_action = None
        self.tool = None

    def initGui(self):
        icon = QIcon(os.path.join(os.path.dirname(__file__), 'icon.svg'))
        self.action = QAction(icon, 'MD_AutoBuilding', self.iface.mainWindow())
        self.action.setObjectName('mdAutoBuildingAction')
        self.action.setToolTip(
            'MD_AutoBuilding (%s) — click 2 corners of one wall, the rest is captured '
            'automatically. +/- tolerance, F flip side, Backspace undo, Esc exit' % DEFAULT_SHORTCUT)
        self.action.setShortcut(QKeySequence(DEFAULT_SHORTCUT))
        self.action.setShortcutContext(Qt.ApplicationShortcut)
        self.action.triggered.connect(self.start_capture)
        self.iface.registerMainWindowAction(self.action, DEFAULT_SHORTCUT)
        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToMenu('&MD_AutoBuilding', self.action)
        self.settings_action = QAction('Settings...', self.iface.mainWindow())
        self.settings_action.triggered.connect(self.open_settings)
        self.iface.addPluginToMenu('&MD_AutoBuilding', self.settings_action)

    def open_settings(self):
        dlg = SettingsDialog(self.iface.mainWindow())
        if dlg.exec_():
            dlg.save()

    def start_capture(self):
        self.tool = AutoBuildingTool(self.iface, self._tool_finished)
        self.iface.mapCanvas().setMapTool(self.tool)
        self.iface.messageBar().pushMessage(
            'MD_AutoBuilding',
            ('Click two corners of one wall of the building (the rest is automatic). '
             if get_cfg()['mode'] == 'two' else 'Click inside a building. ') +
            '+/- tolerance, F flip side, Backspace undo, Esc exit.',
            Qgis.Info, 5)

    def _tool_finished(self, tool):
        if self.iface.mapCanvas().mapTool() is tool:
            self.iface.mapCanvas().unsetMapTool(tool)
        self.tool = None

    def unload(self):
        if self.tool is not None:
            if self.iface.mapCanvas().mapTool() is self.tool:
                self.iface.mapCanvas().unsetMapTool(self.tool)
            self.tool = None
        if self.action is not None:
            self.iface.unregisterMainWindowAction(self.action)
            self.iface.removeToolBarIcon(self.action)
            self.iface.removePluginMenu('&MD_AutoBuilding', self.action)
            self.action = None
        if self.settings_action is not None:
            self.iface.removePluginMenu('&MD_AutoBuilding', self.settings_action)
            self.settings_action = None
