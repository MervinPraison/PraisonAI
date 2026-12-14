import { JobsClient, type JobSubmitRequest } from 'praisonai';

async function main() {
  const jobs = new JobsClient({
    baseUrl: process.env.PRAISONAI_JOBS_URL,
    apiKey: process.env.PRAISONAI_JOBS_API_KEY,
  });
  const request: JobSubmitRequest = { prompt: 'Suggest three names for a community garden.' };
  const { job_id } = await jobs.submit(request, {
    idempotencyKey: process.env.PRAISONAI_JOB_IDEMPOTENCY_KEY,
  });
  console.log(await jobs.list({ page: 1, pageSize: 5 }));

  const status = await jobs.getStatus(job_id);
  console.log(status);
  if (status.status === 'queued' || status.status === 'running') {
    if (process.argv.includes('--cancel')) console.log(await jobs.cancel(job_id));
  } else {
    console.log(await jobs.getResult(job_id));
  }
}

main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
