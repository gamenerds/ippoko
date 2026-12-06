import IppokoOrbCore
import XCTest

final class AudibleTranscriptTests: XCTestCase {
    private let sentence = "Hello there, my friend. How are you today?"

    /// One reply of one clip that is audible from t=10 to t=12.
    private func speaking(_ text: String = "Hello there, my friend. How are you today?") -> AudibleTranscript {
        var t = AudibleTranscript()
        t.receiveFullText(replyId: "r1", text: text)
        t.enqueueClip(id: "c1", replyId: "r1", text: text, startTime: 10, duration: 2)
        return t
    }

    func testAFreshReplyShowsOnlyWhatHasBeenHeard() {
        var t = AudibleTranscript()
        t.receiveFullText(replyId: "r1", text: "First sentence. Second sentence.")
        XCTAssertEqual(t.mode, .audibleOnly)
        XCTAssertTrue(t.hasReply)
        XCTAssertEqual(t.displayedText(at: 0), "")
        XCTAssertTrue(t.hasUnheardText(at: 0))
    }

    func testNothingIsAudibleBeforeTheClipStarts() {
        let t = speaking()
        XCTAssertEqual(t.audibleText(at: 9.99), "")
        XCTAssertEqual(t.audibleText(at: 10), "")
        XCTAssertTrue(t.hasActivePlayback(at: 9))
    }

    func testWordsAppearProgressivelyAndNeverMidWord() {
        let t = speaking()
        let words = sentence.split(separator: " ").map(String.init)
        var previous = ""
        for step in 1...200 {
            let shown = t.audibleText(at: 10 + Double(step) * 0.01)
            XCTAssertTrue(sentence.hasPrefix(shown))
            XCTAssertGreaterThanOrEqual(shown.count, previous.count)
            let shownWords = shown.split(separator: " ").map(String.init)
            XCTAssertEqual(shownWords, Array(words.prefix(shownWords.count)), "cut mid-word: \(shown)")
            previous = shown
        }
        XCTAssertEqual(t.audibleText(at: 10.01), "Hello")
        let midway = t.audibleText(at: 11).split(separator: " ").count
        XCTAssertTrue((2..<words.count).contains(midway), "\(midway) words at the midpoint")
        XCTAssertEqual(t.audibleText(at: 12), sentence)
    }

    func testTheActiveWindowSkipsSilenceAroundTheSpeech() {
        var t = AudibleTranscript()
        t.enqueueClip(id: "c1", replyId: "r1", text: "One two", startTime: 10, duration: 3, activeWindow: (start: 1, end: 2))
        XCTAssertEqual(t.audibleText(at: 10.9), "")
        XCTAssertEqual(t.audibleText(at: 11.01), "One")
        XCTAssertEqual(t.audibleText(at: 12), "One two")
        XCTAssertTrue(t.hasActivePlayback(at: 12.5))
    }

    func testClipsQueuedBackToBackPlayInOrder() {
        var t = AudibleTranscript()
        t.receiveFullText(replyId: "r1", text: "First one. Second one.")
        t.enqueueClip(id: "a", replyId: "r1", text: "First one.", startTime: 10, duration: 1)
        t.enqueueClip(id: "b", replyId: "r1", text: "Second one.", startTime: 11, duration: 1)
        XCTAssertEqual(t.audibleText(at: 10.3), "First")
        XCTAssertEqual(t.audibleText(at: 11), "First one.")
        XCTAssertEqual(t.audibleText(at: 11.1), "First one. Second")
        t.clipFinished(id: "a", now: 10.95)
        t.clipFinished(id: "b", now: 11.95)
        XCTAssertEqual(t.audibleText(at: 12), "First one. Second one.")
        XCTAssertFalse(t.hasUnheardText(at: 12))
        XCTAssertFalse(t.hasActivePlayback(at: 12))
    }

    func testAnInterruptionFreezesTheTextAndDropsQueuedClips() {
        var t = AudibleTranscript()
        t.enqueueClip(id: "a", replyId: "r1", text: "One two three four", startTime: 10, duration: 2)
        t.enqueueClip(id: "b", replyId: "r1", text: "Never heard.", startTime: 12, duration: 1)
        t.clipFinished(id: "a", now: 11)
        let frozen = t.audibleText(at: 11)
        XCTAssertFalse(frozen.isEmpty)
        XCTAssertNotEqual(frozen, "One two three four")
        XCTAssertEqual(t.audibleText(at: 20), frozen)
        XCTAssertFalse(t.hasActivePlayback(at: 11))
    }

    func testStopAllFreezesAtTheMomentPlaybackStops() {
        var t = speaking()
        let before = t.audibleText(at: 11)
        t.stopAll(at: 11)
        XCTAssertEqual(t.audibleText(at: 30), before)
        XCTAssertFalse(t.hasActivePlayback(at: 11))
        t.clipFinished(id: "c1", now: 11.05)
        XCTAssertEqual(t.audibleText(at: 30), before)
    }

    func testStoppingBeforeAClipStartsLeavesItSilent() {
        var t = speaking()
        t.stopAll(at: 9)
        XCTAssertEqual(t.audibleText(at: 30), "")
    }

    func testShowAllRevealsTheWholeReplyAndTogglesBack() {
        var t = speaking()
        t.toggleMode()
        XCTAssertEqual(t.mode, .showAll)
        XCTAssertEqual(t.displayedText(at: 9), sentence)
        t.toggleMode()
        XCTAssertEqual(t.displayedText(at: 9), "")
    }

    func testShowAllFallsBackToTheAudibleTextWithoutAFullText() {
        var t = AudibleTranscript()
        t.receiveAudibleChunk(replyId: "r1", text: "Heard this.")
        t.toggleMode()
        XCTAssertEqual(t.displayedText(at: 0), "Heard this.")
    }

    func testANewReplyResetsToAudibleOnly() {
        var t = speaking()
        t.toggleMode()
        t.receiveFullText(replyId: "r2", text: "Something new.")
        XCTAssertEqual(t.mode, .audibleOnly)
        XCTAssertEqual(t.displayedText(at: 30), "")
        XCTAssertEqual(t.fullText, "Something new.")
    }

    func testAClipFromANewReplyArrivingBeforeItsTextStartsFresh() {
        var t = speaking()
        t.toggleMode()
        t.enqueueClip(id: "c2", replyId: "r2", text: "Next reply.", startTime: 20, duration: 1)
        XCTAssertEqual(t.mode, .audibleOnly)
        XCTAssertEqual(t.fullText, "")
        XCTAssertEqual(t.audibleText(at: 21), "Next reply.")
        t.receiveFullText(replyId: "r2", text: "Next reply. And more.")
        XCTAssertEqual(t.audibleText(at: 21), "Next reply.")
        XCTAssertTrue(t.hasUnheardText(at: 21))
    }

    func testTheFullTextGrowsWithinAReply() {
        var t = speaking("Hello.")
        t.receiveFullText(replyId: "r1", text: "Hello. More is coming.")
        XCTAssertEqual(t.audibleText(at: 12), "Hello.")
        XCTAssertTrue(t.hasUnheardText(at: 12))
    }

    func testRepliesWithoutAnIdAreToldApartByTheirText() {
        var t = AudibleTranscript()
        t.receiveFullText(replyId: "", text: "One.")
        t.receiveAudibleChunk(replyId: "", text: "One.")
        t.receiveFullText(replyId: "", text: "One. Two.")
        XCTAssertEqual(t.audibleText(at: 0), "One.")
        t.receiveFullText(replyId: "", text: "Another reply.")
        XCTAssertEqual(t.audibleText(at: 0), "")
    }

    func testChimesWithoutTextAddNothing() {
        var t = speaking()
        t.enqueueClip(id: "chime", replyId: "r1", text: "  ", startTime: 12, duration: 1)
        XCTAssertEqual(t.clips.count, 1)
    }

    func testSaySentencesAreHeardWholeAsTheyArrive() {
        var t = AudibleTranscript()
        t.receiveFullText(replyId: "r1", text: "One. Two.")
        t.receiveAudibleChunk(replyId: "r1", text: "One.")
        XCTAssertEqual(t.audibleText(at: 0), "One.")
        t.receiveAudibleChunk(replyId: "r1", text: "Two.")
        XCTAssertEqual(t.audibleText(at: 0), "One. Two.")
        XCTAssertFalse(t.hasActivePlayback(at: 0))
        t.receiveAudibleChunk(replyId: "r2", text: "Fresh.")
        XCTAssertEqual(t.audibleText(at: 0), "Fresh.")
        XCTAssertEqual(t.fullText, "")
    }

    func testASeededReplyCountsAsHeard() {
        let t = AudibleTranscript.seeded("From before the restart.")
        XCTAssertEqual(t.mode, .audibleOnly)
        XCTAssertEqual(t.displayedText(at: 0), "From before the restart.")
        XCTAssertFalse(t.hasUnheardText(at: 0))
        XCTAssertFalse(t.hasActivePlayback(at: 0))
        XCTAssertFalse(AudibleTranscript.seeded("").hasReply)
    }

    func testMarkdownTheVoiceSkipsIsNotUnheard() {
        var t = AudibleTranscript()
        t.receiveFullText(replyId: "r1", text: "This is **bold**.\n\nDone.")
        t.receiveAudibleChunk(replyId: "r1", text: "This is bold.")
        t.receiveAudibleChunk(replyId: "r1", text: "Done.")
        XCTAssertFalse(t.hasUnheardText(at: 0))
    }

    func testTheSpeechWindowTrimsSilence() {
        let rate = 24_000.0
        let silence = [Float](repeating: 0, count: 12_000), speech = (0..<24_000).map { 0.3 * Float(sin(Double($0) * 0.05)) }
        let window = AudibleTranscript.activeSpeechWindow(samples: silence + speech + silence + silence, sampleRate: rate)
        XCTAssertEqual(window.start, 0.5, accuracy: 0.03)
        XCTAssertEqual(window.end, 1.5, accuracy: 0.03)
        let quiet = AudibleTranscript.activeSpeechWindow(samples: silence, sampleRate: rate)
        XCTAssertEqual(quiet.start, 0)
        XCTAssertEqual(quiet.end, 0.5, accuracy: 0.001)
    }

    func testPauseFreezesRevealAndResumeShiftsRemainingClips() {
        var t = AudibleTranscript()
        t.receiveFullText(replyId: "r1", text: "One two three four. Five six.")
        t.enqueueClip(id: "a", replyId: "r1", text: "One two three four.", startTime: 10, duration: 2)
        t.enqueueClip(id: "b", replyId: "r1", text: "Five six.", startTime: 12, duration: 1)

        let atPause = t.audibleText(at: 11)
        t.pausePlayback(at: 11)
        XCTAssertEqual(t.audibleText(at: 13), atPause)
        XCTAssertTrue(t.hasActivePlayback(at: 13))

        t.resumePlayback(at: 14)
        XCTAssertEqual(t.audibleText(at: 14), atPause)
        XCTAssertEqual(t.audibleText(at: 15), "One two three four.")
        XCTAssertEqual(t.audibleText(at: 16), "One two three four. Five six.")
        t.clipFinished(id: "a", now: 15)
        t.clipFinished(id: "b", now: 16)
        XCTAssertFalse(t.hasActivePlayback(at: 16))
    }

    func testStopAllWhilePausedFreezesAtPausePoint() {
        var t = speaking()
        let atPause = t.audibleText(at: 11)
        t.pausePlayback(at: 11)
        t.stopAll(at: 14)
        XCTAssertEqual(t.audibleText(at: 20), atPause)
        XCTAssertFalse(t.hasActivePlayback(at: 14))
    }

    func testPausePersistsAcrossEmptyQueueAndNewReplyUntilResume() {
        var t = AudibleTranscript()
        t.pausePlayback(at: 10)
        t.receiveFullText(replyId: "r2", text: "Hello world.")
        t.enqueueClip(id: "c1", replyId: "r2", text: "Hello world.", startTime: 10.08, duration: 2)
        XCTAssertEqual(t.audibleText(at: 12), "")
        t.resumePlayback(at: 13)
        XCTAssertEqual(t.audibleText(at: 13), "")
        XCTAssertEqual(t.audibleText(at: 15.08), "Hello world.")
    }
}
