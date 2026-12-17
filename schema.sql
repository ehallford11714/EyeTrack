CREATE TABLE IF NOT EXISTS studio.trials (
  trial_id bigint PRIMARY KEY,
  captured_at timestamptz NOT NULL,
  batch text NOT NULL,
  task text NOT NULL CHECK (task IN ('passage','letter','motion','blind100')),
  mode text NOT NULL CHECK (mode IN ('train','test','infer')),
  target text, checksum text NOT NULL, signal jsonb NOT NULL,
  face jsonb, verdict jsonb, rejection text
);
DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='studio.trials'::regclass
      AND conname='trials_task_check' AND pg_get_constraintdef(oid) NOT LIKE '%blind100%') THEN
    ALTER TABLE studio.trials DROP CONSTRAINT trials_task_check,
      ADD CONSTRAINT trials_task_check CHECK(task IN ('passage','letter','motion','blind100'));
  END IF;
END $$;
CREATE INDEX IF NOT EXISTS idx_training ON studio.trials(task,target)
  WHERE mode='train' AND rejection IS NULL;
CREATE INDEX IF NOT EXISTS idx_history ON studio.trials(captured_at DESC,trial_id DESC);
CREATE TABLE IF NOT EXISTS studio.saccades (
  trial_id bigint NOT NULL REFERENCES studio.trials(trial_id) ON DELETE CASCADE,
  ordinal integer NOT NULL,
  start_ms double precision, span_ms double precision, kind text,
  angle_deg double precision, amplitude_px double precision, speed_px_s double precision,
  PRIMARY KEY(trial_id,ordinal)
);
ALTER TABLE studio.saccades ADD COLUMN IF NOT EXISTS amplitude_eye_widths double precision,
  ADD COLUMN IF NOT EXISTS speed_eye_widths_s double precision;
CREATE TABLE IF NOT EXISTS studio.demonstrations (
  seed integer PRIMARY KEY, payload jsonb NOT NULL
);
