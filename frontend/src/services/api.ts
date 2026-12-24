import type {
  CalibrationRead,
  Camera,
  CameraDetail,
  ComplianceSummary,
  DetectionListResponse,
  EvidenceListResponse,
  HealthStatusResponse,
  IncidentReportRead,
  Intersection,
  NumberPlateListResponse,
  NumberPlateRead,
  OverviewAnalytics,
  ProcessingJob,
  RetentionCleanupResponse,
  RetentionPolicyRead,
  ReviewActionRequest,
  StreamStatusRead,
  TokenResponse,
  TrafficAnalytics,
  UserRead,
  VehicleCountAnalytics,
  VehicleTrackDetail,
  VehicleTrackListResponse,
  VideoDetail,
  VideoDetectionSummary,
  VideoListResponse,
  ViolationAnalytics,
  ViolationDetail,
  ViolationListResponse,
  ViolationRead,
  AssistantQueryResponse,
  HardNegativesExportResult,
  ShiftSummaryReport,
  WatchlistEntry,
} from '../types/traffic';

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, '') || 'http://localhost:8000/api/v1';

export const AUTH_TOKEN_KEY = 'trafficmind_token';

function authHeaders(): Record<string, string> {
  const token = localStorage.getItem(AUTH_TOKEN_KEY);
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...authHeaders(),
      ...options?.headers,
    },
    ...options,
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(`API ${response.status}: ${text || response.statusText}`);
  }

  return response.json() as Promise<T>;
}

export const apiClient = {
  login: (email: string, password: string) =>
    request<TokenResponse>('/auth/login', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    }),
  getMe: () => request<UserRead>('/auth/me'),
  getUsers: () => request<UserRead[]>('/auth/users'),
  createUser: (payload: {
    email: string;
    full_name: string;
    password: string;
    role: string;
  }) =>
    request<UserRead>('/auth/users', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updateUser: (
    userId: number,
    payload: { role?: string; is_active?: boolean; full_name?: string }
  ) =>
    request<UserRead>(`/auth/users/${userId}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),
  getHealth: () => request<HealthStatusResponse>('/health'),
  getIntersections: () => request<Intersection[]>('/intersections'),
  getCameras: () => request<Camera[]>('/cameras'),
  getCameraDetail: (cameraId: number) => request<CameraDetail>(`/cameras/${cameraId}`),
  calibrateCamera: (
    cameraId: number,
    imagePoints: number[][],
    groundPointsM: number[][],
    speedToleranceKmph: number = 5.0
  ) =>
    request<CalibrationRead>(`/cameras/${cameraId}/calibrate`, {
      method: 'POST',
      body: JSON.stringify({
        image_points: imagePoints,
        ground_points_m: groundPointsM,
        speed_tolerance_kmph: speedToleranceKmph,
      }),
    }),

  getVideos: (cameraId?: number) =>
    request<VideoListResponse>(cameraId ? `/videos?camera_id=${cameraId}` : '/videos'),

  getVideoDetail: (videoId: number) => request<VideoDetail>(`/videos/${videoId}`),

  deleteVideo: async (videoId: number): Promise<void> => {
    const response = await fetch(`${API_BASE_URL}/videos/${videoId}`, {
      method: 'DELETE',
      headers: {
        ...authHeaders(),
      },
    });
    if (!response.ok) {
      throw new Error(`Delete failed (${response.status})`);
    }
  },

  triggerVideoProcess: (videoId: number, mode: 'ai_pipeline' | 'ingestion_check' = 'ai_pipeline') =>
    request<ProcessingJob>(`/videos/${videoId}/process`, {
      method: 'POST',
      body: JSON.stringify({ mode }),
    }),

  getJob: (jobId: number) => request<ProcessingJob>(`/jobs/${jobId}`),

  getVideoDetectionSummary: (videoId: number) =>
    request<VideoDetectionSummary>(`/videos/${videoId}/detection-summary`),

  getDetections: (params: {
    videoId?: number;
    frameNumber?: number;
    label?: string;
    limit?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params.videoId !== undefined) qs.set('video_id', String(params.videoId));
    if (params.frameNumber !== undefined) qs.set('frame_number', String(params.frameNumber));
    if (params.label) qs.set('label', params.label);
    qs.set('limit', String(params.limit ?? 50));
    return request<DetectionListResponse>(`/detections?${qs.toString()}`);
  },

  getTracks: (params: {
    videoId?: number;
    vehicleClass?: string;
    hasViolations?: boolean;
    plateStatus?: string;
    search?: string;
    limit?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params.videoId !== undefined) qs.set('video_id', String(params.videoId));
    if (params.vehicleClass) qs.set('vehicle_class', params.vehicleClass);
    if (params.hasViolations !== undefined) qs.set('has_violations', String(params.hasViolations));
    if (params.plateStatus) qs.set('plate_status', params.plateStatus);
    if (params.search) qs.set('search', params.search);
    qs.set('limit', String(params.limit ?? 50));
    return request<VehicleTrackListResponse>(`/tracks?${qs.toString()}`);
  },

  getTrackDetail: (trackId: number) => request<VehicleTrackDetail>(`/tracks/${trackId}`),

  getVehicleAnalytics: (videoId?: number, cameraId?: number, intersectionId?: number) => {
    const qs = new URLSearchParams();
    if (videoId !== undefined) qs.set('video_id', String(videoId));
    if (cameraId !== undefined) qs.set('camera_id', String(cameraId));
    if (intersectionId !== undefined) qs.set('intersection_id', String(intersectionId));
    const q = qs.toString();
    return request<VehicleCountAnalytics>(`/analytics/vehicles${q ? `?${q}` : ''}`);
  },

  getOverviewAnalytics: (cameraId?: number, intersectionId?: number) => {
    const qs = new URLSearchParams();
    if (cameraId !== undefined) qs.set('camera_id', String(cameraId));
    if (intersectionId !== undefined) qs.set('intersection_id', String(intersectionId));
    const q = qs.toString();
    return request<OverviewAnalytics>(`/analytics/overview${q ? `?${q}` : ''}`);
  },

  getComplianceAnalytics: (cameraId?: number, intersectionId?: number) => {
    const qs = new URLSearchParams();
    if (cameraId !== undefined) qs.set('camera_id', String(cameraId));
    if (intersectionId !== undefined) qs.set('intersection_id', String(intersectionId));
    const q = qs.toString();
    return request<ComplianceSummary>(`/analytics/compliance${q ? `?${q}` : ''}`);
  },

  getViolationAnalytics: (params?: {
    cameraId?: number;
    intersectionId?: number;
    violationType?: string;
    dateFrom?: string;
    dateTo?: string;
  }) => {
    const qs = new URLSearchParams();
    if (params?.cameraId !== undefined) qs.set('camera_id', String(params.cameraId));
    if (params?.intersectionId !== undefined) qs.set('intersection_id', String(params.intersectionId));
    if (params?.violationType) qs.set('violation_type', params.violationType);
    if (params?.dateFrom) qs.set('date_from', params.dateFrom);
    if (params?.dateTo) qs.set('date_to', params.dateTo);
    const q = qs.toString();
    return request<ViolationAnalytics>(`/analytics/violations${q ? `?${q}` : ''}`);
  },

  getTrafficAnalytics: (cameraId?: number, intersectionId?: number) => {
    const qs = new URLSearchParams();
    if (cameraId !== undefined) qs.set('camera_id', String(cameraId));
    if (intersectionId !== undefined) qs.set('intersection_id', String(intersectionId));
    const q = qs.toString();
    return request<TrafficAnalytics>(`/analytics/traffic${q ? `?${q}` : ''}`);
  },

  getRetentionPolicy: () => request<RetentionPolicyRead>('/system/retention'),

  triggerRetentionCleanup: (payload: {
    raw_video_days?: number;
    evidence_days?: number;
    dry_run?: boolean;
  }) =>
    request<RetentionCleanupResponse>('/system/retention/cleanup', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getViolations: (params: {
    videoId?: number;
    cameraId?: number;
    violationType?: string;
    reviewStatus?: string;
    minConfidence?: number;
    limit?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params.videoId !== undefined) qs.set('video_id', String(params.videoId));
    if (params.cameraId !== undefined) qs.set('camera_id', String(params.cameraId));
    if (params.violationType) qs.set('violation_type', params.violationType);
    if (params.reviewStatus) qs.set('review_status', params.reviewStatus);
    if (params.minConfidence !== undefined) qs.set('min_confidence', String(params.minConfidence));
    qs.set('limit', String(params.limit ?? 50));
    return request<ViolationListResponse>(`/violations?${qs.toString()}`);
  },

  getViolationDetail: (violationId: number) =>
    request<ViolationDetail>(`/violations/${violationId}`),

  reviewViolation: (violationId: number, reviewStatus: 'approved' | 'rejected' | 'pending') =>
    request<ViolationDetail>(`/violations/${violationId}/review`, {
      method: 'PATCH',
      body: JSON.stringify({ review_status: reviewStatus }),
    }),

  getPlates: (params: { videoId?: number; search?: string; limit?: number }) => {
    const qs = new URLSearchParams();
    if (params.videoId !== undefined) qs.set('video_id', String(params.videoId));
    if (params.search) qs.set('search', params.search);
    qs.set('limit', String(params.limit ?? 50));
    return request<NumberPlateListResponse>(`/plates?${qs.toString()}`);
  },

  correctPlate: (plateId: number, correctedText: string) =>
    request<NumberPlateRead>(`/plates/${plateId}/correct`, {
      method: 'PATCH',
      body: JSON.stringify({ corrected_text: correctedText }),
    }),

  getEvidenceCatalog: (params?: {
    violation_type?: string;
    review_status?: string;
    camera_id?: number;
    limit?: number;
    offset?: number;
  }) => {
    const q = new URLSearchParams();
    if (params?.violation_type) q.set('violation_type', params.violation_type);
    if (params?.review_status) q.set('review_status', params.review_status);
    if (params?.camera_id !== undefined) q.set('camera_id', String(params.camera_id));
    if (params?.limit !== undefined) q.set('limit', String(params.limit));
    if (params?.offset !== undefined) q.set('offset', String(params.offset));
    const qs = q.toString();
    return request<EvidenceListResponse>(`/evidence${qs ? `?${qs}` : ''}`);
  },

  submitReviewAction: (violationId: number, payload: ReviewActionRequest) =>
    request<ViolationRead>(`/violations/${violationId}/review`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),

  getIncidentReport: (violationId: number) =>
    request<IncidentReportRead>(`/evidence/${violationId}/report`),

  getExportZipUrl: (violationId: number) =>
    `${API_BASE_URL}/evidence/${violationId}/export-zip`,

  startCameraStream: (cameraId: number, streamUrl?: string) =>
    request<StreamStatusRead>(`/cameras/${cameraId}/stream/start`, {
      method: 'POST',
      body: JSON.stringify(streamUrl ? { stream_url: streamUrl } : {}),
    }),

  stopCameraStream: (cameraId: number) =>
    request<StreamStatusRead>(`/cameras/${cameraId}/stream/stop`, {
      method: 'POST',
    }),

  getCameraStreamStatus: (cameraId: number) =>
    request<StreamStatusRead>(`/cameras/${cameraId}/stream/status`),

  getCameraStreamSnapshotUrl: (cameraId: number) =>
    `${API_BASE_URL}/cameras/${cameraId}/stream/snapshot`,

  getAssistantSuggestions: () => request<string[]>('/assistant/suggestions'),

  queryAssistant: (query: string, cameraId?: number, intersectionId?: number) =>
    request<AssistantQueryResponse>('/assistant/query', {
      method: 'POST',
      body: JSON.stringify({
        query,
        camera_id: cameraId ?? null,
        intersection_id: intersectionId ?? null,
      }),
    }),

  getWatchlist: (activeOnly = true) =>
    request<WatchlistEntry[]>(`/watchlist?active_only=${activeOnly}`),

  addWatchlistEntry: (payload: {
    plate_number: string;
    reason: string;
    severity?: string;
    notes?: string;
  }) =>
    request<WatchlistEntry>('/watchlist', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  deleteWatchlistEntry: (entryId: number) =>
    request<void>(`/watchlist/${entryId}`, { method: 'DELETE' }),

  exportHardNegatives: () =>
    request<HardNegativesExportResult>('/evidence/export-hard-negatives', {
      method: 'POST',
    }),

  getShiftReport: (params?: {
    cameraId?: number;
    intersectionId?: number;
    dateFrom?: string;
    dateTo?: string;
  }) => {
    const qs = new URLSearchParams();
    if (params?.cameraId !== undefined) qs.set('camera_id', String(params.cameraId));
    if (params?.intersectionId !== undefined) qs.set('intersection_id', String(params.intersectionId));
    if (params?.dateFrom) qs.set('date_from', params.dateFrom);
    if (params?.dateTo) qs.set('date_to', params.dateTo);
    const q = qs.toString();
    return request<ShiftSummaryReport>(`/analytics/shift-report${q ? `?${q}` : ''}`);
  },

  uploadVideo: (
    file: File,
    cameraId: number,
    onProgress?: (pct: number) => void
  ): Promise<VideoDetail> => {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', `${API_BASE_URL}/videos/upload`);
      const token = localStorage.getItem(AUTH_TOKEN_KEY);
      if (token) {
        xhr.setRequestHeader('Authorization', `Bearer ${token}`);
      }

      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable && onProgress) {
          onProgress(Math.round((event.loaded / event.total) * 100));
        }
      };

      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(JSON.parse(xhr.responseText) as VideoDetail);
        } else {
          try {
            const err = JSON.parse(xhr.responseText);
            reject(new Error(err.detail || `Upload failed (${xhr.status})`));
          } catch {
            reject(new Error(`Upload failed (${xhr.status})`));
          }
        }
      };

      xhr.onerror = () => reject(new Error('Network error during video upload.'));

      const formData = new FormData();
      formData.append('file', file);
      formData.append('camera_id', String(cameraId));
      xhr.send(formData);
    });
  },

  uploadImages: async (
    files: File[],
    cameraId: number,
    autoProcess = true
  ): Promise<VideoDetail[]> => {
    const formData = new FormData();
    for (const f of files) {
      formData.append('files', f);
    }
    formData.append('camera_id', String(cameraId));
    formData.append('auto_process', String(autoProcess));

    const response = await fetch(`${API_BASE_URL}/images/upload`, {
      method: 'POST',
      headers: {
        ...authHeaders(),
      },
      body: formData,
    });
    if (!response.ok) {
      const text = await response.text();
      throw new Error(text || `Image upload failed (${response.status})`);
    }
    return response.json() as Promise<VideoDetail[]>;
  },

  getImages: (cameraId?: number) =>
    request<VideoListResponse>(cameraId ? `/images?camera_id=${cameraId}` : '/images'),
};
