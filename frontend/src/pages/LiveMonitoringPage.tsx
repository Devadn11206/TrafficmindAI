import { useCallback, useEffect, useState } from 'react';
import { useOutletContext } from 'react-router-dom';
import { AlertCircle, Bell, Eye, Film, Image as ImageIcon, Play, Radio, Square, Trash2, Upload } from 'lucide-react';
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { useAuth } from '../context/AuthContext';
import { useTrafficWebSocket, type TrafficWsEvent } from '../hooks/useTrafficWebSocket';
import { apiClient } from '../services/api';
import type {
  Camera,
  DetectionRead,
  PreviewFrame,
  StreamStatusRead,
  VideoDetail,
  VideoDetectionSummary,
  VideoRecord,
} from '../types/traffic';

interface LayoutContext {
  cameras: Camera[];
}

function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatTimestamp(sec: number): string {
  const mins = Math.floor(sec / 60);
  const rem = (sec % 60).toFixed(2).padStart(5, '0');
  return `${String(mins).padStart(2, '0')}:${rem}s`;
}

function JobStatusBadge({ status }: { status?: string }) {
  const s = status || 'queued';
  const styles: Record<string, string> = {
    completed: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    processing: 'bg-blue-50 text-blue-700 border-blue-200',
    failed: 'bg-red-50 text-red-700 border-red-200',
    queued: 'bg-slate-100 text-slate-700 border-slate-200',
  };
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium border capitalize ${
        styles[s] || styles.queued
      }`}
    >
      {s}
    </span>
  );
}

export function LiveMonitoringPage() {
  const { cameras } = useOutletContext<LayoutContext>();
  const [selectedCameraId, setSelectedCameraId] = useState<number>(0);
  const [videos, setVideos] = useState<VideoRecord[]>([]);
  const [uploading, setUploading] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [selectedVideo, setSelectedVideo] = useState<VideoDetail | null>(null);
  const [activeFrame, setActiveFrame] = useState<PreviewFrame | null>(null);

  // Phase 3 Detection & Annotated Video State
  const [summary, setSummary] = useState<VideoDetectionSummary | null>(null);
  const [detections, setDetections] = useState<DetectionRead[]>([]);
  const [videoViewMode, setVideoViewMode] = useState<'annotated' | 'original'>('annotated');
  const [filterClass, setFilterClass] = useState<string>('');
  const [filterFrame, setFilterFrame] = useState<string>('');
  const { hasRole } = useAuth();
  const canOperate = hasRole('admin', 'operator');
  const [wsAlerts, setWsAlerts] = useState<TrafficWsEvent[]>([]);
  const [wsJobStage, setWsJobStage] = useState<{ pct: number; stage: string } | null>(null);
  const [streamStatus, setStreamStatus] = useState<StreamStatusRead | null>(null);
  const [rtspUrlInput, setRtspUrlInput] = useState('');
  const [snapshotTick, setSnapshotTick] = useState(0);

  useEffect(() => {
    if (!selectedCameraId) return;
    apiClient.getCameraStreamStatus(selectedCameraId).then(setStreamStatus).catch(() => {});
  }, [selectedCameraId]);

  useEffect(() => {
    if (!streamStatus || streamStatus.stream_status !== 'online') return;
    const t = setInterval(() => setSnapshotTick((n) => n + 1), 2000);
    return () => clearInterval(t);
  }, [streamStatus?.stream_status]);

  const activeJobId = selectedVideo?.jobs[0]?.id;
  const wsChannels = activeJobId ? ['violations:all', `job:${activeJobId}`] : ['violations:all'];

  useTrafficWebSocket(wsChannels, (evt) => {
    if (evt.type === 'new_violation_candidate') {
      setWsAlerts((prev) => [evt, ...prev].slice(0, 10));
    } else if (evt.type === 'job_progress') {
      const pct = Number(evt.data.progress_pct ?? 0);
      const stage = String(evt.data.current_stage ?? '');
      setWsJobStage({ pct, stage });
      if (pct >= 100 && selectedVideo) {
        loadVideos();
        loadDetectionData(selectedVideo.id);
      }
    }
  });

  useEffect(() => {
    if (cameras.length > 0 && selectedCameraId === 0) {
      setSelectedCameraId(cameras[0].id);
    }
  }, [cameras, selectedCameraId]);

  const loadVideos = useCallback(async () => {
    try {
      const res = await apiClient.getVideos();
      setVideos(res.items);
    } catch {
      // Backend might be offline
    }
  }, []);

  useEffect(() => {
    loadVideos();
  }, [loadVideos]);

  const loadDetectionData = useCallback(
    async (videoId: number) => {
      try {
        const [sumRes, detRes] = await Promise.all([
          apiClient.getVideoDetectionSummary(videoId),
          apiClient.getDetections({
            videoId,
            label: filterClass || undefined,
            frameNumber: filterFrame !== '' ? Number(filterFrame) : undefined,
            limit: 100,
          }),
        ]);
        setSummary(sumRes);
        setDetections(detRes.items);
      } catch {
        setSummary(null);
        setDetections([]);
      }
    },
    [filterClass, filterFrame]
  );

  useEffect(() => {
    if (selectedVideo) {
      loadDetectionData(selectedVideo.id);
    }
  }, [selectedVideo, loadDetectionData]);

  // Poll active job if queued or processing
  useEffect(() => {
    const latestJob = selectedVideo?.jobs[0];
    if (!selectedVideo || !latestJob) return;
    if (latestJob.status !== 'queued' && latestJob.status !== 'processing') return;

    const timer = setInterval(async () => {
      try {
        const updated = await apiClient.getVideoDetail(selectedVideo.id);
        setSelectedVideo(updated);
        await loadVideos();
        if (updated.jobs[0]?.status === 'completed') {
          await loadDetectionData(updated.id);
        }
      } catch {
        // ignore transient poll error
      }
    }, 2000);
    return () => clearInterval(timer);
  }, [selectedVideo, loadVideos, loadDetectionData]);

  const handleFileUpload = async (file: File | undefined) => {
    if (!file || !selectedCameraId) return;
    setErrorMsg(null);
    setUploading(true);
    setUploadPct(0);
    try {
      const detail = await apiClient.uploadVideo(file, selectedCameraId, setUploadPct);
      await loadVideos();
      setSelectedVideo(detail);
      setActiveFrame(detail.preview_frames[0] || null);
      if (detail.media_type === 'image') {
        await loadDetectionData(detail.id);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Upload failed.');
    } finally {
      setUploading(false);
    }
  };

  const handleImagesUpload = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0 || !selectedCameraId) return;
    setErrorMsg(null);
    setUploading(true);
    setUploadPct(30);
    try {
      const items = await apiClient.uploadImages(Array.from(fileList), selectedCameraId, true);
      setUploadPct(100);
      await loadVideos();
      if (items.length > 0) {
        setSelectedVideo(items[0]);
        setActiveFrame(items[0].preview_frames[0] || null);
        await loadDetectionData(items[0].id);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Image upload failed.');
    } finally {
      setUploading(false);
    }
  };

  const handleInspectVideo = async (videoId: number) => {
    setErrorMsg(null);
    try {
      const detail = await apiClient.getVideoDetail(videoId);
      setSelectedVideo(detail);
      setActiveFrame(detail.preview_frames[0] || null);
      await loadDetectionData(videoId);
      setTimeout(() => {
        document.getElementById('media-inspector-panel')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 50);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load video details.');
    }
  };

  const handleTriggerProcess = async (videoId: number) => {
    setErrorMsg(null);
    try {
      await apiClient.triggerVideoProcess(videoId, 'ai_pipeline');
      await loadVideos();
      const updated = await apiClient.getVideoDetail(videoId);
      setSelectedVideo(updated);
      setActiveFrame(updated.preview_frames[0] || null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to start processing job.');
    }
  };

  const handleDeleteVideo = async (videoId: number) => {
    setErrorMsg(null);
    try {
      await apiClient.deleteVideo(videoId);
      if (selectedVideo?.id === videoId) {
        setSelectedVideo(null);
        setSummary(null);
        setDetections([]);
        setActiveFrame(null);
      }
      await loadVideos();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to delete video.');
    }
  };

  const chartData = summary
    ? Object.entries(summary.class_counts).map(([name, count]) => ({ name, count }))
    : [];

  const activeJob = selectedVideo?.jobs[0];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-slate-900">
            Media Ingestion &amp; AI Analysis
          </h1>
          <p className="text-xs text-slate-500">
            Upload traffic footage, run YOLOv26s GPU vehicle detection, and inspect annotated H.264
            output
          </p>
        </div>

        <div className="flex items-center gap-2">
          <select
            value={selectedCameraId}
            onChange={(e) => setSelectedCameraId(Number(e.target.value))}
            className="border border-slate-200 rounded px-2.5 py-1.5 text-xs bg-white text-slate-700"
          >
            {cameras.map((c) => (
              <option key={c.id} value={c.id}>
                {c.camera_code} — {c.name}
              </option>
            ))}
          </select>

          <label className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-slate-900 text-white text-xs font-medium cursor-pointer hover:bg-slate-800">
            <Upload className="h-3.5 w-3.5" />
            <span>{uploading ? `Uploading ${uploadPct}%` : 'Upload Video'}</span>
            <input
              type="file"
              accept=".mp4,.avi,.mov,.mkv,.jpg,.jpeg,.png,.webp"
              disabled={uploading || !selectedCameraId}
              className="hidden"
              onChange={(e) => handleFileUpload(e.target.files?.[0])}
            />
          </label>

          <label className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-blue-600 text-white text-xs font-medium cursor-pointer hover:bg-blue-700">
            <ImageIcon className="h-3.5 w-3.5" />
            <span>Upload Images</span>
            <input
              type="file"
              accept=".jpg,.jpeg,.png,.webp"
              multiple
              disabled={uploading || !selectedCameraId}
              className="hidden"
              onChange={(e) => handleImagesUpload(e.target.files)}
            />
          </label>
        </div>
      </div>

      {uploading && (
        <div className="bg-white border border-slate-200 rounded-md p-3">
          <div className="flex justify-between text-xs text-slate-600 mb-1">
            <span>Uploading &amp; extracting metadata/frames...</span>
            <span className="font-mono">{uploadPct}%</span>
          </div>
          <div className="w-full h-2 bg-slate-100 rounded overflow-hidden">
            <div
              className="h-full bg-slate-900 transition-all duration-150"
              style={{ width: `${uploadPct}%` }}
            />
          </div>
        </div>
      )}

      {errorMsg && (
        <div className="bg-red-50 border border-red-200 text-red-700 rounded-md p-3 flex items-center gap-2 text-xs">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}

      <div className="bg-white border border-slate-200 rounded-md p-4">
        <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide mb-3">
          Uploaded Media ({videos.length})
        </h2>
        {videos.length === 0 ? (
          <div className="text-xs text-slate-500 py-8 text-center">
            No videos uploaded yet. Select a camera and upload a traffic video above.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 text-slate-500">
                <tr>
                  <th className="py-2 pr-3 font-medium">Preview</th>
                  <th className="py-2 pr-3 font-medium">Filename</th>
                  <th className="py-2 pr-3 font-medium">Resolution</th>
                  <th className="py-2 pr-3 font-medium">FPS</th>
                  <th className="py-2 pr-3 font-medium">Duration</th>
                  <th className="py-2 pr-3 font-medium">Job Status</th>
                  <th className="py-2 font-medium text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {videos.map((v) => (
                  <tr key={v.id} className="hover:bg-slate-50">
                    <td className="py-2 pr-3">
                      {v.thumbnail_url ? (
                        <img
                          src={v.thumbnail_url}
                          alt={v.filename}
                          className="h-10 w-16 object-cover rounded border border-slate-200"
                        />
                      ) : (
                        <div className="h-10 w-16 bg-slate-100 rounded border border-slate-200 flex items-center justify-center">
                          <Film className="h-4 w-4 text-slate-400" />
                        </div>
                      )}
                    </td>
                    <td className="py-2 pr-3 font-medium text-slate-900">
                      <div className="flex items-center gap-2">
                        <span>{v.filename}</span>
                        <span
                          className={`text-[10px] px-1.5 py-0.5 rounded border font-semibold uppercase ${
                            v.media_type === 'image'
                              ? 'bg-blue-50 text-blue-700 border-blue-200'
                              : 'bg-slate-100 text-slate-600 border-slate-200'
                          }`}
                        >
                          {v.media_type === 'image' ? 'Image' : 'Video'}
                        </span>
                      </div>
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-600">
                      {v.width}x{v.height}
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-600">
                      {v.media_type === 'image' ? '—' : v.fps}
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-600">
                      {v.media_type === 'image' ? '—' : `${v.duration_sec.toFixed(2)}s`}
                    </td>
                    <td className="py-2 pr-3">
                      <JobStatusBadge status={v.latest_job?.status} />
                    </td>
                    <td className="py-2 text-right space-x-2">
                      <button
                        onClick={() => handleInspectVideo(v.id)}
                        className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-200 text-slate-700 hover:bg-slate-100"
                      >
                        <Eye className="h-3 w-3" />
                        <span>Inspect</span>
                      </button>
                      <button
                        onClick={() => handleTriggerProcess(v.id)}
                        className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-900 text-white hover:bg-slate-800"
                      >
                        <Play className="h-3 w-3" />
                        <span>Run Pipeline</span>
                      </button>
                      <button
                        onClick={() => handleDeleteVideo(v.id)}
                        className="inline-flex items-center gap-1 px-2 py-1 rounded border border-red-200 text-red-600 hover:bg-red-50"
                        title="Delete video and all related data"
                      >
                        <Trash2 className="h-3 w-3" />
                        <span>Delete</span>
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {selectedVideo && (
        <div id="media-inspector-panel" className="bg-white border border-slate-200 rounded-md p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Video Inspector — {selectedVideo.filename}
              </h2>
              <div className="flex flex-wrap gap-3 text-[11px] text-slate-500 mt-1 font-mono">
                <span>
                  {selectedVideo.width}x{selectedVideo.height}
                </span>
                <span>{selectedVideo.fps} FPS</span>
                <span>{selectedVideo.duration_sec.toFixed(2)}s</span>
                <span>{formatBytes(selectedVideo.file_size_bytes)}</span>
                {summary?.model_version && (
                  <span className="text-slate-700 font-semibold">
                    Model: {summary.model_version}
                  </span>
                )}
              </div>
            </div>
            <div className="flex items-center gap-2">
              <JobStatusBadge status={activeJob?.status} />
              {activeJob && (activeJob.status === 'processing' || activeJob.status === 'queued') && (
                <span className="text-xs font-mono text-blue-700">
                  {activeJob.progress_pct.toFixed(0)}% ({activeJob.current_stage})
                </span>
              )}
              {activeJob?.status === 'failed' && activeJob.error_message && (
                <span
                  className="text-xs font-mono text-red-600 max-w-xs truncate"
                  title={activeJob.error_message}
                >
                  {activeJob.error_message}
                </span>
              )}
              <button
                onClick={() => handleTriggerProcess(selectedVideo.id)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-slate-900 text-white text-xs font-medium hover:bg-slate-800"
              >
                <Play className="h-3.5 w-3.5" />
                <span>Run Vehicle Detection</span>
              </button>
            </div>
          </div>

          {selectedVideo.media_type === 'image' && (selectedVideo.annotated_image_url || selectedVideo.video_url) && (
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-800">
                  Annotated Image Forensic Viewer ({videoViewMode === 'annotated' ? 'Annotated Output' : 'Original'})
                </span>
                <div className="inline-flex rounded border border-slate-200 overflow-hidden text-xs">
                  <button
                    onClick={() => setVideoViewMode('annotated')}
                    className={`px-2.5 py-1 ${
                      videoViewMode === 'annotated'
                        ? 'bg-slate-900 text-white'
                        : 'bg-white text-slate-600'
                    }`}
                  >
                    Annotated Output
                  </button>
                  <button
                    onClick={() => setVideoViewMode('original')}
                    className={`px-2.5 py-1 ${
                      videoViewMode === 'original'
                        ? 'bg-slate-900 text-white'
                        : 'bg-white text-slate-600'
                    }`}
                  >
                    Original Image
                  </button>
                </div>
              </div>
              <div className="border border-slate-200 rounded bg-slate-950 p-2 flex justify-center">
                <img
                  src={
                    videoViewMode === 'annotated'
                      ? selectedVideo.annotated_image_url || selectedVideo.video_url || ''
                      : selectedVideo.video_url || selectedVideo.annotated_image_url || ''
                  }
                  alt={selectedVideo.filename}
                  className="max-h-[460px] object-contain rounded"
                />
              </div>
            </div>
          )}

          {selectedVideo.media_type !== 'image' && summary?.annotated_video_url && (
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-800">
                  Video Playback ({videoViewMode === 'annotated' ? 'Annotated Output' : 'Original'})
                </span>
                <div className="inline-flex rounded border border-slate-200 overflow-hidden text-xs">
                  <button
                    onClick={() => setVideoViewMode('annotated')}
                    className={`px-2.5 py-1 ${
                      videoViewMode === 'annotated'
                        ? 'bg-slate-900 text-white'
                        : 'bg-white text-slate-600'
                    }`}
                  >
                    Annotated Output
                  </button>
                  <button
                    onClick={() => setVideoViewMode('original')}
                    className={`px-2.5 py-1 ${
                      videoViewMode === 'original'
                        ? 'bg-slate-900 text-white'
                        : 'bg-white text-slate-600'
                    }`}
                  >
                    Original Footage
                  </button>
                </div>
              </div>
              <video
                key={`${selectedVideo.id}-${videoViewMode}-${activeJob?.status ?? 'none'}`}
                src={`${
                  import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, '') ||
                  'http://localhost:8000/api/v1'
                }/videos/${selectedVideo.id}/stream?kind=${videoViewMode}`}
                controls
                className="w-full max-h-96 rounded border border-slate-200 bg-black"
              />
            </div>
          )}

          {summary && summary.total_detections > 0 && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 pt-2">
              <div className="border border-slate-200 rounded p-3">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-semibold text-slate-800">
                    Class Breakdown ({summary.total_detections} total ·{' '}
                    {summary.avg_vehicles_per_frame}/frame)
                  </span>
                </div>
                <div className="h-48">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData}>
                      <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Bar dataKey="count" fill="#0f172a" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="border border-slate-200 rounded p-3 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-slate-800">
                    Frame Detections ({detections.length})
                  </span>
                  <div className="flex items-center gap-2">
                    <select
                      value={filterClass}
                      onChange={(e) => setFilterClass(e.target.value)}
                      className="border border-slate-200 rounded px-2 py-1 text-xs bg-white"
                    >
                      <option value="">All Classes</option>
                      {Object.keys(summary.class_counts).map((cls) => (
                        <option key={cls} value={cls}>
                          {cls}
                        </option>
                      ))}
                    </select>
                    <input
                      type="number"
                      placeholder="Frame #"
                      value={filterFrame}
                      onChange={(e) => setFilterFrame(e.target.value)}
                      className="border border-slate-200 rounded px-2 py-1 text-xs w-20"
                    />
                  </div>
                </div>
                <div className="max-h-44 overflow-y-auto">
                  <table className="w-full text-left text-[11px]">
                    <thead className="border-b border-slate-200 text-slate-500 sticky top-0 bg-white">
                      <tr>
                        <th className="py-1 pr-2">Frame</th>
                        <th className="py-1 pr-2">Class</th>
                        <th className="py-1 pr-2">Conf</th>
                        <th className="py-1">BBox</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono">
                      {detections.map((d) => (
                        <tr key={d.id}>
                          <td className="py-1 pr-2">#{d.frame_number}</td>
                          <td className="py-1 pr-2 capitalize font-sans">{d.label}</td>
                          <td className="py-1 pr-2">{(d.confidence * 100).toFixed(1)}%</td>
                          <td className="py-1 text-slate-500">
                            [{d.bbox.map((v) => Math.round(v)).join(', ')}]
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {activeFrame && (
            <div className="border border-slate-200 rounded bg-slate-50 p-3">
              <div className="flex justify-between text-xs text-slate-600 mb-2 font-mono">
                <span>Keyframe #{activeFrame.frame_number}</span>
                <span>Timestamp: {formatTimestamp(activeFrame.timestamp_sec)}</span>
              </div>
              <img
                src={activeFrame.image_url}
                alt={`Frame ${activeFrame.frame_number}`}
                className="max-h-64 mx-auto rounded border border-slate-200 object-contain"
              />
            </div>
          )}

          <div>
            <div className="text-xs font-medium text-slate-700 mb-2">
              Extracted Keyframes ({selectedVideo.preview_frames.length})
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 gap-2">
              {selectedVideo.preview_frames.map((pf) => (
                <button
                  key={pf.frame_number}
                  onClick={() => setActiveFrame(pf)}
                  className={`text-left border rounded p-1 transition-colors ${
                    activeFrame?.frame_number === pf.frame_number
                      ? 'border-slate-900 ring-1 ring-slate-900 bg-slate-50'
                      : 'border-slate-200 hover:border-slate-400'
                  }`}
                >
                  <img
                    src={pf.image_url}
                    alt={`Frame ${pf.frame_number}`}
                    className="w-full h-16 object-cover rounded"
                  />
                  <div className="mt-1 text-[10px] font-mono text-slate-600 flex justify-between">
                    <span>#{pf.frame_number}</span>
                    <span>{formatTimestamp(pf.timestamp_sec)}</span>
                  </div>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* RTSP Live Stream Panel */}
      <div className="bg-white border border-slate-200 rounded-md p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Radio className="h-4 w-4 text-blue-600" />
            <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide">
              RTSP / IP Camera Live Stream
            </h2>
            <span
              className={`text-[10px] px-2 py-0.5 rounded-full border font-semibold uppercase ${
                streamStatus?.stream_status === 'online'
                  ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                  : streamStatus?.stream_status === 'degraded' ||
                      streamStatus?.stream_status === 'starting'
                    ? 'bg-amber-50 text-amber-700 border-amber-200'
                    : 'bg-slate-100 text-slate-600 border-slate-200'
              }`}
            >
              {streamStatus?.stream_status === 'online'
                ? `Live RTSP (${streamStatus.measured_fps.toFixed(1)} FPS)`
                : streamStatus?.stream_status || 'Stopped'}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              value={rtspUrlInput}
              onChange={(e) => setRtspUrlInput(e.target.value)}
              placeholder="rtsp://... or local .mp4 path"
              className="px-2.5 py-1 text-xs border border-slate-200 rounded bg-slate-50 w-56 font-mono"
            />
            <button
              type="button"
              disabled={!canOperate || !selectedCameraId}
              title={!canOperate ? 'Operator or Admin role required' : 'Start RTSP Stream'}
              onClick={() =>
                apiClient
                  .startCameraStream(selectedCameraId, rtspUrlInput.trim() || undefined)
                  .then(setStreamStatus)
                  .catch((e) => setErrorMsg(e instanceof Error ? e.message : 'Stream start failed'))
              }
              className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-40"
            >
              <Play className="h-3 w-3" />
              <span>Start Stream</span>
            </button>
            <button
              type="button"
              disabled={!canOperate || !selectedCameraId}
              title={!canOperate ? 'Operator or Admin role required' : 'Stop RTSP Stream'}
              onClick={() =>
                apiClient
                  .stopCameraStream(selectedCameraId)
                  .then(setStreamStatus)
                  .catch(() => {})
              }
              className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded border border-slate-200 text-slate-700 hover:bg-slate-50 disabled:opacity-40"
            >
              <Square className="h-3 w-3" />
              <span>Stop Stream</span>
            </button>
          </div>
        </div>

        {streamStatus?.stream_status === 'online' && selectedCameraId > 0 && (
          <div className="border border-slate-200 rounded bg-slate-950 p-2 flex justify-center">
            <img
              src={`${apiClient.getCameraStreamSnapshotUrl(selectedCameraId)}?t=${snapshotTick}`}
              alt="Live RTSP Snapshot"
              className="max-h-60 object-contain rounded"
            />
          </div>
        )}
      </div>

      {/* Real-Time WebSocket Violation Alert Feed */}
      <div className="bg-white border border-slate-200 rounded-md p-4">
        <div className="flex items-center justify-between mb-2">
          <div className="flex items-center gap-2">
            <Bell className="h-4 w-4 text-amber-600" />
            <h2 className="text-xs font-semibold text-slate-800 uppercase tracking-wide">
              Real-Time Violation Alert Feed ({wsAlerts.length})
            </h2>
          </div>
          {wsJobStage && (
            <span className="text-[11px] font-mono text-blue-700 bg-blue-50 border border-blue-200 px-2 py-0.5 rounded tabular-nums">
              Job: {wsJobStage.pct.toFixed(0)}% ({wsJobStage.stage})
            </span>
          )}
        </div>
        {wsAlerts.length === 0 ? (
          <p className="text-xs text-slate-400">
            Listening on WebSocket channel <code className="font-mono">violations:all</code>. Live violation candidates will stream here during inference.
          </p>
        ) : (
          <div className="divide-y divide-slate-100">
            {wsAlerts.map((evt, idx) => (
              <div key={idx} className="py-2 flex items-center justify-between text-xs">
                <div>
                  <span className="font-mono font-semibold text-slate-900">
                    {String(evt.data.violation_code || 'VIO')}
                  </span>{' '}
                  <span className="capitalize text-red-700 font-medium">
                    {String(evt.data.violation_type || '').replace(/_/g, ' ')}
                  </span>{' '}
                  <span className="text-slate-500 font-mono">
                    {String(evt.data.registration_number || 'UNREADABLE')}
                  </span>
                </div>
                <span className="text-[11px] font-mono text-slate-500 tabular-nums">
                  {evt.timestamp}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
