create extension if not exists vector with schema extensions;

create table if not exists public.video_chunks (
    id text primary key,
    video_id text not null,
    chunk_id integer not null,
    content text not null,
    start_time double precision not null,
    end_time double precision not null,
    embedding extensions.vector(768) not null,
    unique (video_id, chunk_id)
);

alter table public.video_chunks enable row level security;
grant select, insert, update, delete on public.video_chunks to service_role;

create or replace function public.match_video_chunks(
    query_embedding extensions.vector(768),
    match_video_id text,
    match_count integer
)
returns table (
    id text,
    video_id text,
    chunk_id integer,
    content text,
    start_time double precision,
    end_time double precision,
    similarity double precision
)
language sql
stable
set search_path = public, extensions
as $$
    select
        chunks.id,
        chunks.video_id,
        chunks.chunk_id,
        chunks.content,
        chunks.start_time,
        chunks.end_time,
        1 - (chunks.embedding <=> query_embedding) as similarity
    from public.video_chunks as chunks
    where chunks.video_id = match_video_id
    order by chunks.embedding <=> query_embedding
    limit greatest(1, least(match_count, 20));
$$;

grant execute on function public.match_video_chunks(
    extensions.vector,
    text,
    integer
) to service_role;
