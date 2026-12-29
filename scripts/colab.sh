#!/usr/bin/env bash
# Train on a Colab GPU from this computer.
#
#   scripts/colab.sh start L4                 rent a machine (costs units until "stop"!)
#   scripts/colab.sh train baseline [options] set up, train, evaluate; options go to roof3d.train
#   scripts/colab.sh job tune scripts/x.py .. run another Python script or module (-m) instead of training
#   scripts/colab.sh put baseline             copy its best model from here to the machine
#   scripts/colab.sh save baseline            copy the results so far to runs/baseline
#   scripts/colab.sh stop                     give the machine back
#
# Is no machine available? Start one on the Colab web page and link it with scripts/colab_adopt.py.
#
# Run "colab drivemount -s roof3d" between start and train to connect Google Drive. The machine then takes
# the dataset from there instead of downloading it from Zenodo, and copies the results there after every epoch.
#
# Keep this computer awake and online while training runs: Colab ended an earlier machine within an hour
# after this computer went to sleep. "save" collects results only while the machine still exists.
#
# Colab deletes the machine's files when it ends, so "train" also runs "save" every hour. If the
# machine disappears, "start" a new one and give the same "train" command: it continues from
# runs/<name>/last.pt.
set -euo pipefail
cd "$(dirname "$0")/.."
session=${SESSION:-roof3d}  # set SESSION to use a second machine at the same time

# Download next to the old file first, so a broken download cannot destroy a good one.
fetch() {
    colab download -s "$session" "/content/runs/$name/$1" "runs/$name/$1.part" ||
        { echo "not available (yet): $1" >&2; return 1; }
}

# Run code on the machine: "colab exec" with the given options and the text from standard input.
# Some connections break (2 of 14 in a test), and then colab hangs. So stop it and connect again. The code
# may then run twice; the training job allows that: it skips what is done and waits for an earlier copy.
remote() {
    local input attempt status
    input=$(cat)
    for attempt in {1..20}; do
        status=0
        # The first line is the program's process number, so that we can stop exactly this one.
        sh -c 'echo $$; exec colab "$@" 2>&1' sh exec -s "$session" "$@" <<<"$input" | {
            read -r program
            while IFS= read -r line; do
                printf '%s\n' "$line"
                [[ $line != "RuntimeError: Connection was lost."* ]] || { kill "$program"; exit 99; }
            done
        } || status=$?
        [[ $status == 99 ]] || return "$status"
        echo "connecting again (attempt $attempt failed)" >&2
        sleep 1
    done
    return 1
}

# Upload in small pieces: colab gives each upload only 30 seconds, too little for a whole checkpoint.
send() {
    local target=/content/runs/$name/$1 pieces piece answer
    pieces=$(mktemp -d)
    split -a 3 -b "${PIECE_BYTES:-8000000}" "runs/$name/$1" "$pieces/piece-"
    for piece in "$pieces"/piece-*; do
        colab upload -s "$session" "$piece" "/content/${piece##*/}" ||
            colab upload -s "$session" "$piece" "/content/${piece##*/}" || { rm -r "$pieces"; return 1; }
    done
    rm -r "$pieces"
    # Join the pieces; the file gets its real name only if it is identical to ours.
    answer=$(echo "%%bash
cat /content/piece-* > '$target.part'
rm /content/piece-*
[[ \$(cksum < '$target.part') == '$(cksum <"runs/$name/$1")' ]] && mv '$target.part' '$target' && echo RECEIVED" |
        remote)
    [[ $answer == *RECEIVED* ]] || { echo "$1 did not arrive intact: $answer" >&2; return 1; }
}

send_code() {
    local folders=(src/roof3d)
    for folder in scripts tests; do [[ ! -d $folder ]] || folders+=("$folder"); done
    COPYFILE_DISABLE=1 tar czf "$archive" --exclude __pycache__ pyproject.toml "${folders[@]}"
    colab upload -s "$session" "$archive" /content/code.tgz
}

save_every_hour() {
    # When asked to stop: during the wait, stop at once; during a copy, finish the copy first.
    trap 'kill "$nap" 2>/dev/null; exit 0' TERM
    while true; do
        sleep "${SAVE_EVERY:-3600}" &
        nap=$!
        wait "$nap"
        date
        scripts/colab.sh save "$name" || true
    done
}

stop_saving() {
    [[ -z $saver ]] || { kill -TERM "$saver"; wait "$saver"; } || true
    saver=
}

case "${1:-}" in
start)
    case "${2:-}" in
    T4 | L4 | A100 | G4) colab new -s "$session" --gpu "$2" ;; # others: colab silently gives an A100
    *) echo "choose T4, L4, A100 or G4" >&2; exit 1 ;;
    esac
    ;;
train)
    name=${2:?give the run a name}
    shift 2
    mkdir -p "runs/$name"
    archive=$(mktemp)
    tracker=
    saver=
    # At the end, also after an error: let the tracker upload the last results and finish.
    trap 'rm -f "$archive"; stop_saving; [[ -z $tracker ]] || { kill -TERM "$tracker"; wait "$tracker"; } || true' EXIT
    send_code
    if [[ -f runs/$name/last.pt ]]; then
        # Never replace a checkpoint that is already on the machine: it is newer than ours.
        answer=$(echo "%%bash
mkdir -p '/content/runs/$name'
rm -f /content/piece-*  # left over from an upload that broke off
[[ -f '/content/runs/$name/last.pt' ]] && echo HAS_CHECKPOINT || echo EMPTY" | remote)
        case "$answer" in
        *HAS_CHECKPOINT*) ;;
        *EMPTY*)
            # last.pt goes last: if the copying breaks off, the next attempt sends everything again
            for file in log.jsonl best.pt last.pt; do
                send "$file"
            done
            ;;
        *) echo "cannot read the machine's files: $answer" >&2; exit 1 ;;
        esac
    fi
    # Send every finished epoch to Weights & Biases. If that fails, training simply continues.
    uv run python -m roof3d.track "runs/$name" --follow "$session" >"runs/$name/track.log" 2>&1 &
    tracker=$!
    save_every_hour >>"runs/$name/save.log" 2>&1 &
    saver=$!
    # --timeout 0: do not give up during long silent steps such as the dataset download
    # JOB= : the machine still remembers an earlier job and would run that one instead of the training
    remote --timeout 0 --env "RUN_NAME=$name" --env "JOB=" --env "TRAIN_ARGS=$*" --env "KEEP_MINUTES=${KEEP_MINUTES:-45}" -f scripts/colab_job.py </dev/null 2>&1 |
        tee -a "runs/$name/job.log"
    stop_saving # two copies at the same time would write the same files
    scripts/colab.sh save "$name"
    ;;
put)
    name=${2:?which run?}
    echo "%%bash
mkdir -p '/content/runs/$name'
rm -f /content/piece-*" | remote
    send best.pt
    ;;
job)
    name=${2:?give the job a name}
    shift 2
    mkdir -p "runs/$name"
    archive=$(mktemp)
    trap 'rm -f "$archive"' EXIT
    send_code
    remote --timeout 0 --env "RUN_NAME=$name" --env "JOB=$*" --env "KEEP_MINUTES=${KEEP_MINUTES:-45}" -f scripts/colab_job.py </dev/null 2>&1 |
        tee -a "runs/$name/job.log"
    scripts/colab.sh save "$name"
    ;;
save)
    name=${2:?which run?}
    mkdir -p "runs/$name"
    # Training goes on during the copy. last.pt comes first, so that the other files are never older than
    # it, and the two checkpoints are replaced only together: last.pt refers to the model in best.pt.
    if fetch last.pt && fetch best.pt; then
        mv "runs/$name/best.pt.part" "runs/$name/best.pt"
        mv "runs/$name/last.pt.part" "runs/$name/last.pt"
    fi
    for file in config.json log.jsonl metrics.json prediction.png; do
        if fetch "$file"; then mv "runs/$name/$file.part" "runs/$name/$file"; fi
    done
    ;;
stop) colab stop -s "$session" ;;
*) sed -n '2,9p' "$0"; exit 1 ;;
esac
